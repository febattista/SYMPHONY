/*===========================================================================*/
/*                                                                           */
/* This file is part of the SYMPHONY MILP Solver Framework.                  */
/*                                                                           */
/* SYMPHONY was jointly developed by Ted Ralphs (ted@lehigh.edu) and         */
/* Laci Ladanyi (ladanyi@us.ibm.com).                                        */
/*                                                                           */
/* (c) Copyright 2026 Lehigh University. All Rights Reserved.                */
/*                                                                           */
/* This software is licensed under the Eclipse Public License. Please see    */
/* accompanying file for terms.                                              */
/*                                                                           */
/*===========================================================================*/

/*===========================================================================*\
 * A test of warm starts and of the dual function on sequences of problems.
 *
 * Each problem is solved, changed a little and solved again with
 * sym_warm_solve(), several times. A change is one of the right hand side, of
 * only one side of rows, of the objective, of column bounds, or none. Some
 * solves are first stopped at a node limit and then continued. After each
 * solve this checks that
 *
 *  - the warm solve gives the result of a solve from scratch with the default
 *    parameters (and small random problems that of an enumeration);
 *  - the dual function is the optimal value at all right hand sides solved
 *    since the objective, the column bounds or the ranges were changed last;
 *  - it isn't above the optimal value at the right hand side solved next, and
 *    not when the solve was stopped;
 *  - all this holds for the function given by sym_get_dual_func_leaves() too.
 *
 * Usage: warmStartTest [options] [file.mps ...]
 *
 *  -random N       test N random problems (default 100 if there are no files)
 *  -only K         test only the random problem K, to repeat a failure
 *  -steps N        solves of each problem (default 8)
 *  -seed N         for other changes and random problems (default 1)
 *  -change WHAT    rhs, sides, obj, bounds or all (default all)
 *  -stop PERCENT   how many solves are stopped first and continued (default 25)
 *  -time T         time limit of a solve in seconds (default 10)
 *  -p NAME VALUE   set an integer parameter of the warm solves, for example
 *                  warm_start_dual_bounds 1
 *  -valid          only check that the dual function is a bound, for
 *                  parameters that make it weaker, like cuts
 *  -exact          solve files with a granularity near 0, to check that the
 *                  leaves give the optimal value too (always done for half of
 *                  the random problems)
 *  -constant       random problems have an objective constant
 *  -write DIR      write each problem solved to DIR, and the results to
 *                  DIR/results.txt, to check them with another solver
 *  -v              print a line for each problem
 *
 * The exit code is 0 if all checks passed.
\*===========================================================================*/

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include "omp.h"
#endif

#include "symphony.h"
#include "sym_master.h"

/* Without this, only the warm starts are tested. The class DualFunction isn't
   exported from a Windows DLL, and only Clp gives the rays. */
#if defined(SENSITIVITY_ANALYSIS) && defined(__OSI_CLP__) && !defined(_WIN32)
#define TEST_DUAL_FUNCTION
#include "DualFunction.hpp"
#endif

static const double INF = std::numeric_limits<double>::infinity();

struct Problem {
   std::string name;
   int n, m;
   std::vector<int> start, index;
   std::vector<double> value, obj, lb, ub, rhs, range;
   std::vector<char> isInt, sense;
   int objSense;       /* 1, or -1 for a maximization problem */
   double constant;
   bool small;         /* solve it by enumeration too */
   bool exact;         /* solve it with a granularity near 0 */
};

/* Costs are optimal values in the minimization sense: infinity if the problem
   is infeasible. If a solve was stopped, known is false and cost is that of
   the best solution. */
struct Result {
   bool known;
   double cost;
};

struct Options {
   int numRandom, only, steps, seed, stop;
   std::string change, writeDir;
   double timeLimit;
   bool valid, exact, constant, verbose;
   std::vector<std::pair<std::string, int> > params;
   Options(): numRandom(-1), only(-1), steps(8), seed(1), stop(25),
	      change("all"), timeLimit(10), valid(false), exact(false),
	      constant(false), verbose(false) {}
};

static Options opt;
static int numChecks = 0, numFailures = 0, numSolves = 0, numInfeasible = 0;
static int numUnknown = 0, numStopped = 0, numTight = 0;
static double warmTime = 0, coldTime = 0, buildTime = 0, evalTime = 0;
static std::mt19937 generator;

/*===========================================================================*/

static double now()
{
   return std::chrono::duration<double>(std::chrono::steady_clock::now().
					time_since_epoch()).count();
}

static int randomInt(int from, int to)
{
   return from + static_cast<int>(generator() %
				  static_cast<unsigned int>(to - from + 1));
}

static bool isInfinite(double value)
{
   return fabs(value) >= SYM_INFINITY;
}

/* Tolerance for comparing two costs of about this size */
static double tolerance(double cost)
{
   return fabs(cost) == INF ? 0.0 : 1e-5*std::max(1.0, fabs(cost));
}

static void check(bool passed, const Problem &p, int step, const char *what,
		  double value, double expected)
{
   numChecks++;
   if (!passed){
      numFailures++;
      if (numFailures <= 50){
	 printf("FAILED: %s (seed %d), solve %d: %s: %.10g, expected %.10g\n",
		p.name.c_str(), opt.seed, step, what, value, expected);
      }
   }
}

/*===========================================================================*/
/* Load the problem in a new environment */

static sym_environment *load(Problem &p, bool warm)
{
   sym_environment *env = sym_open_environment();
   sym_set_int_param(env, "verbosity", -10);
   sym_set_int_param(env, "max_active_nodes", 1);
   sym_set_dbl_param(env, "time_limit", opt.timeLimit);
   sym_explicit_load_problem(env, p.n, p.m, p.start.data(), p.index.data(),
			     p.value.data(), p.lb.data(), p.ub.data(),
			     p.isInt.data(), p.obj.data(), NULL,
			     p.sense.data(), p.rhs.data(), p.range.data(),
			     TRUE);
   sym_set_obj_sense(env, p.objSense);
   sym_set_dbl_param(env, "obj_offset", p.constant);
   if (warm){
#ifdef TEST_DUAL_FUNCTION
      sym_set_int_param(env, "keep_dual_function_description", TRUE);
#else
      sym_set_int_param(env, "keep_warm_start", TRUE);
      sym_set_int_param(env, "generate_cgl_cuts", FALSE);
      sym_set_int_param(env, "do_reduced_cost_fixing", FALSE);
      sym_set_int_param(env, "prep_level", 0);
#endif
      for (size_t k = 0; k < opt.params.size(); k++){
	 sym_set_int_param(env, opt.params[k].first.c_str(),
			   opt.params[k].second);
      }
      if (p.exact){
	 sym_set_dbl_param(env, "granularity", 2e-7);
      }
   }
   return env;
}

/*===========================================================================*/

static bool read(const char *file, Problem &p)
{
   sym_environment *env = sym_open_environment();
   int nz;

   sym_set_int_param(env, "verbosity", -10);
   if (sym_read_mps(env, const_cast<char *>(file)) < 0 || !env->mip ||
       env->mip->n <= 0){
      sym_close_environment(env);
      return false;
   }
   p.name = file;
   p.name = p.name.substr(p.name.rfind('/') + 1);
   sym_get_num_cols(env, &p.n);
   sym_get_num_rows(env, &p.m);
   sym_get_num_elements(env, &nz);
   p.start.resize(p.n + 1);
   p.index.resize(nz);
   p.value.resize(nz);
   p.obj.resize(p.n);
   p.lb.resize(p.n);
   p.ub.resize(p.n);
   p.isInt.resize(p.n);
   p.rhs.resize(p.m);
   p.range.resize(p.m);
   p.sense.resize(p.m + 1);
   sym_get_matrix(env, &nz, p.start.data(), p.index.data(), p.value.data());
   sym_get_obj_coeff(env, p.obj.data());
   sym_get_col_lower(env, p.lb.data());
   sym_get_col_upper(env, p.ub.data());
   sym_get_row_sense(env, p.sense.data());
   sym_get_rhs(env, p.rhs.data());
   sym_get_row_range(env, p.range.data());
   for (int j = 0; j < p.n; j++){
      sym_is_integer(env, j, &p.isInt[j]);
   }
   sym_get_obj_sense(env, &p.objSense);
   p.constant = 0.0;
   p.small = false;
   p.exact = opt.exact;
   sym_close_environment(env);
   return true;
}

/*===========================================================================*/
/* Random problems of four kinds: small ones with rows of all types (solved by
   enumeration too), knapsacks with several rows, fixed charge problems and
   covering problems */

static void makeRandom(int number, Problem &p)
{
   int kind = number % 4;
   std::vector<double> matrix; /* by columns */

   generator.seed(1000003u*static_cast<unsigned int>(opt.seed) + number);
   p.name = "random " + std::to_string(number);
   p.small = kind == 0;
   p.exact = (number/4) % 2 == 1;
   p.objSense = kind == 1 || (kind == 0 && randomInt(0, 1)) ? -1 : 1;
   p.constant = opt.constant ? randomInt(-30, 30) : 0;
   p.n = kind == 0 ? randomInt(4, 6) : kind == 1 ? 16 : kind == 2 ? 20 : 18;
   p.m = kind == 0 ? randomInt(2, 4) : kind == 1 ? 4 : kind == 2 ? 8 : 10;
   matrix.assign(p.n*p.m, 0.0);
   p.obj.assign(p.n, 0.0);
   p.lb.assign(p.n, 0.0);
   p.ub.assign(p.n, 1.0);
   p.isInt.assign(p.n, TRUE);
   p.rhs.assign(p.m, 0.0);
   p.range.assign(p.m, 0.0);
   p.sense.assign(p.m, 'L');

   if (kind == 0){
      for (int i = 0; i < p.m; i++){
	 p.sense[i] = "LGLGRE"[randomInt(0, 5)];
	 if (p.sense[i] == 'R'){
	    p.range[i] = randomInt(1, 6);
	 }
	 p.rhs[i] = p.sense[i] == 'E' ? 0 : randomInt(-3, 3);
      }
      for (int j = 0; j < p.n; j++){
	 p.lb[j] = randomInt(0, 2) ? 0 : randomInt(-3, 0);
	 p.ub[j] = p.lb[j] + randomInt(1, 3);
	 p.obj[j] = randomInt(-20, 20);
	 int x = randomInt(static_cast<int>(p.lb[j]),
			   static_cast<int>(p.ub[j]));
	 for (int i = 0; i < p.m; i++){
	    matrix[j*p.m + i] = randomInt(0, 4) ? randomInt(-9, 15) : 0;
	    p.rhs[i] += matrix[j*p.m + i]*x;
	 }
      }
   }else if (kind == 1){
      for (int j = 0; j < p.n; j++){
	 double sum = 0;
	 for (int i = 0; i < p.m; i++){
	    matrix[j*p.m + i] = randomInt(5, 60);
	    p.rhs[i] += matrix[j*p.m + i];
	    sum += matrix[j*p.m + i];
	 }
	 p.obj[j] = floor(sum/p.m) + randomInt(0, 15);
      }
      for (int i = 0; i < p.m; i++){
	 p.rhs[i] = floor(p.rhs[i]/2);
      }
   }else if (kind == 2){
      /* 4 customers with a demand, 4 suppliers with a capacity and a cost */
      for (int s = 0; s < 4; s++){
	 for (int c = 0; c < 4; c++){
	    int j = 4*s + c;
	    p.isInt[j] = FALSE;
	    p.ub[j] = SYM_INFINITY;
	    p.obj[j] = randomInt(100, 900)/100.0;
	    matrix[j*p.m + c] = 1;
	    matrix[j*p.m + 4 + s] = 1;
	 }
	 p.obj[16 + s] = randomInt(2000, 9000)/100.0;
	 matrix[(16 + s)*p.m + 4 + s] = -randomInt(18, 45);
      }
      for (int c = 0; c < 4; c++){
	 p.sense[c] = randomInt(0, 1) ? 'E' : 'G';
	 p.rhs[c] = randomInt(5, 20);
      }
   }else{
      for (int j = 0; j < p.n; j++){
	 int size = 0;
	 p.ub[j] = 2;
	 for (int i = 0; i < p.m; i++){
	    matrix[j*p.m + i] = randomInt(0, 2) == 0;
	    size += matrix[j*p.m + i] > 0;
	 }
	 p.obj[j] = 3 + 2*size + randomInt(0, 4);
      }
      for (int i = 0; i < p.m; i++){
	 p.sense[i] = 'G';
	 p.rhs[i] = randomInt(1, 3);
      }
   }

   p.start.assign(1, 0);
   p.index.clear();
   p.value.clear();
   for (int j = 0; j < p.n; j++){
      for (int i = 0; i < p.m; i++){
	 if (matrix[j*p.m + i] != 0){
	    p.index.push_back(i);
	    p.value.push_back(matrix[j*p.m + i]);
	 }
      }
      p.start.push_back(static_cast<int>(p.index.size()));
   }
}

/*===========================================================================*/
/* Changes from the original problem, so that they don't add up. Each returns
   the problem to the original one in the parts it doesn't change. */

static void changeRhs(const Problem &orig, Problem &p, sym_environment *env)
{
   bool always = randomInt(0, 5) == 0; /* sometimes back to the original */

   for (int i = 0; i < p.m; i++){
      double b = orig.rhs[i];
      int percent = orig.sense[i] == 'E' ? 20 : 60;
      if (b == 0){
	 percent /= 3;
      }
      if (!always && orig.sense[i] != 'N' && randomInt(1, 100) <= percent){
	 b += std::max(2.0, 0.2*fabs(b))*randomInt(-1000, 1000)/1000.0;
	 if (orig.rhs[i] == floor(orig.rhs[i])){
	    b = floor(b + 0.5);
	 }
      }
      if (b == p.rhs[i]){
	 continue;
      }
      p.rhs[i] = b;
      if (p.sense[i] != 'G'){
	 sym_set_row_upper(env, i, b);
      }
      if (p.sense[i] != 'L'){
	 sym_set_row_lower(env, i, p.sense[i] == 'R' ? b - p.range[i] : b);
      }
   }
}

/* Change only one side of ranged rows, and give some of the others a second
   side or take it away again. This changes the ranges, which are a part of the
   problem for the dual function. */

static void changeSides(const Problem &orig, Problem &p, sym_environment *env)
{
   for (int i = 0; i < p.m; i++){
      if (orig.sense[i] == 'E' || orig.sense[i] == 'N' || randomInt(0, 1)){
	 continue;
      }
      double size = std::max(6.0, 0.2*fabs(orig.rhs[i]));
      double width = std::max(1.0, floor(size*randomInt(0, 1000)/1000.0));
      if (orig.sense[i] != 'R' && p.sense[i] == 'R'){
	 /* back to one side, which stays where it is */
	 if (orig.sense[i] == 'L'){
	    sym_set_row_lower(env, i, -SYM_INFINITY);
	 }else{
	    sym_set_row_upper(env, i, SYM_INFINITY);
	    p.rhs[i] -= p.range[i];
	 }
	 p.sense[i] = orig.sense[i];
	 p.range[i] = 0;
      }else if (p.sense[i] == 'G' || (p.sense[i] == 'R' && randomInt(0, 1))){
	 double lower = p.sense[i] == 'G' ? p.rhs[i] : p.rhs[i] - p.range[i];
	 p.rhs[i] = lower + width;
	 p.range[i] = width;
	 p.sense[i] = 'R';
	 sym_set_row_upper(env, i, p.rhs[i]);
      }else{
	 p.range[i] = width;
	 p.sense[i] = 'R';
	 sym_set_row_lower(env, i, p.rhs[i] - width);
      }
   }
}

static void changeObjective(const Problem &orig, Problem &p,
			    sym_environment *env)
{
   for (int j = 0; j < p.n; j++){
      double c = orig.obj[j];
      if (randomInt(0, 3) == 0){
	 /* the problem must not become unbounded */
	 c = c != 0 ? c*randomInt(50, 150)/100.0 :
	    isInfinite(p.lb[j]) || isInfinite(p.ub[j]) ? 0 : randomInt(-1, 1);
	 if (orig.obj[j] == floor(orig.obj[j])){
	    c = floor(c + 0.5);
	 }
      }
      if (c != p.obj[j]){
	 p.obj[j] = c;
	 sym_set_obj_coeff(env, j, c);
      }
   }
}

static void changeBounds(const Problem &orig, Problem &p, sym_environment *env)
{
   for (int j = 0; j < p.n; j++){
      double l = orig.lb[j], u = orig.ub[j];
      if (p.isInt[j] && !isInfinite(l) && u > l &&
	  randomInt(0, std::max(3, p.n/4)) == 0){
	 if (randomInt(0, 1) && !isInfinite(u)){
	    l = u;
	 }else{
	    u = l;
	 }
      }
      if (l != p.lb[j]){
	 p.lb[j] = l;
	 sym_set_col_lower(env, j, l);
      }
      if (u != p.ub[j]){
	 p.ub[j] = u;
	 sym_set_col_upper(env, j, u);
      }
   }
}

/*===========================================================================*/

static Result result(const Problem &p, sym_environment *env)
{
   Result r = {true, INF};
   if (!sym_is_proven_primal_infeasible(env)){
      r.known = sym_is_proven_optimal(env);
      if (r.known || env->best_sol.has_sol){
	 sym_get_obj_val(env, &r.cost);
	 r.cost *= p.objSense;
      }
   }
   return r;
}

static Result solveCold(Problem &p, int step)
{
   sym_environment *env = load(p, false);
   std::string file;

   if (!opt.writeDir.empty()){
      file = p.name + "_" + std::to_string(step);
      std::replace(file.begin(), file.end(), ' ', '_');
      sym_write_mps(env, const_cast<char *>((opt.writeDir + "/" +
					     file).c_str()));
   }
   double t = now();
   sym_solve(env);
   coldTime += now() - t;
   Result r = result(p, env);
   sym_close_environment(env);

   if (!file.empty()){
      FILE *f = fopen((opt.writeDir + "/results.txt").c_str(), "a");
      if (f){
	 fprintf(f, "%s %s %.10g %d\n", file.c_str(), r.known ? "known" :
		 "stopped", r.cost - p.objSense*p.constant, p.objSense);
	 fclose(f);
      }
   }
   return r;
}

/* The optimal cost by enumeration; all columns must be integer and bounded */

static double enumerate(const Problem &p)
{
   std::vector<double> x(p.lb);
   double best = INF;

   for (;;){
      std::vector<double> act(p.m, 0.0);
      double cost = p.objSense*p.constant;
      bool feasible = true;
      int j;
      for (j = 0; j < p.n; j++){
	 cost += p.objSense*p.obj[j]*x[j];
	 for (int k = p.start[j]; k < p.start[j+1]; k++){
	    act[p.index[k]] += p.value[k]*x[j];
	 }
      }
      for (int i = 0; i < p.m; i++){
	 double lower = p.sense[i] == 'L' ? -INF :
	    p.sense[i] == 'R' ? p.rhs[i] - p.range[i] : p.rhs[i];
	 double upper = p.sense[i] == 'G' ? INF : p.rhs[i];
	 feasible = feasible && act[i] >= lower - 1e-9 && act[i] <= upper + 1e-9;
      }
      if (feasible){
	 best = std::min(best, cost);
      }
      for (j = 0; j < p.n && x[j] >= p.ub[j]; j++){
	 x[j] = p.lb[j];
      }
      if (j == p.n){
	 return best;
      }
      x[j]++;
   }
}

/*===========================================================================*/
/* The dual function in the minimization sense */

#ifdef TEST_DUAL_FUNCTION
static double evaluate(const Problem &p, sym_environment *env,
		       std::vector<double> &rhs)
{
   double value = 0, t = now();
   sym_evaluate_dual_function(env, rhs.data(), p.m, &value);
   evalTime += now() - t;
   value *= p.objSense;
   return value >= SYM_INFINITY ? INF : value <= -SYM_INFINITY ? -INF : value;
}

/* The function given by sym_get_dual_func_leaves(), at several right hand
   sides. A leaf without pieces has the bound -infinity. */

static std::vector<double> evaluateLeaves(const Problem &p, int step,
			      sym_environment *env,
			      const std::vector<std::vector<double> > &rhs)
{
   int numDuals, numRays, numLeaves, numPieces, again[4];
   int error = sym_get_dual_func_leaves(env, &numDuals, &numRays, &numLeaves,
					&numPieces, NULL, NULL, NULL, NULL);
   const int num = numDuals + numRays;
   std::vector<double> y(num*p.m + 1), alpha(numPieces + 1);
   std::vector<int> begin(numLeaves + 1), piece(numPieces + 1);

   error += sym_get_dual_func_leaves(env, &again[0], &again[1], &again[2],
				     &again[3], y.data(), begin.data(),
				     piece.data(), alpha.data());
   check(error == 0 && again[0] == numDuals && again[1] == numRays &&
	 again[2] == numLeaves && again[3] == numPieces &&
	 begin[numLeaves] == numPieces, p, step, "the sizes of the leaves",
	 again[3], numPieces);

   std::vector<double> values(rhs.size(), INF);
   for (size_t r = 0; r < rhs.size(); r++){
      for (int leaf = 0; leaf < numLeaves; leaf++){
	 double bound = -INF;
	 for (int k = begin[leaf]; k < begin[leaf+1]; k++){
	    double value = alpha[k], size = fabs(alpha[k]);
	    for (int i = 0; i < p.m; i++){
	       value += y[piece[k]*p.m + i]*rhs[r][i];
	       size += fabs(y[piece[k]*p.m + i]*rhs[r][i]);
	    }
	    if (piece[k] < numDuals){
	       bound = std::max(bound, value);
	    }else if (value > 1e-8*size){
	       bound = INF;
	    }
	 }
	 values[r] = std::min(values[r], bound);
      }
   }
   return values;
}

/*===========================================================================*/
/* Build the dual function, and check it at the right hand sides solved so far,
   whose costs are known, and at the current one */

static void checkFunction(const Problem &p, int step, sym_environment *env,
			  const std::vector<std::vector<double> > &rhs,
			  const std::vector<double> &costs, const Result &cold,
			  bool stopped)
{
   std::vector<std::vector<double> > all(rhs);
   std::vector<double> leaves;
   double t = now();
   int error = sym_build_dual_func(env);
   buildTime += now() - t;

   check(error == FUNCTION_TERMINATED_NORMALLY, p, step, "building the dual "
	 "function", error, FUNCTION_TERMINATED_NORMALLY);
   if (error != FUNCTION_TERMINATED_NORMALLY){
      return;
   }
   all.push_back(p.rhs);
   leaves = evaluateLeaves(p, step, env, all);
   for (size_t k = 0; k < all.size(); k++){
      bool current = k == rhs.size();
      double cost = current ? cold.cost : costs[k], tol = tolerance(cost);
      double bound = evaluate(p, env, all[k]);
      check(bound <= cost + tol, p, step, current ? "dual function above the "
	    "optimal value" : "dual function above an earlier optimal value",
	    bound, cost);
      check(leaves[k] <= cost + tol, p, step, "leaves above the optimal value",
	    leaves[k], cost);
      if (opt.valid || (current && (stopped || !cold.known))){
	 continue;
      }
      numTight++;
      check(bound >= cost - tol, p, step, current ? "dual function below the "
	    "optimal value" : "dual function below an earlier optimal value",
	    bound, cost);
      if (p.exact){
	 check(leaves[k] >= cost - tol, p, step, current ? "leaves below the "
	       "optimal value" : "leaves below an earlier optimal value",
	       leaves[k], cost);
      }
   }
}
#endif

/*===========================================================================*/

static void test(const Problem &orig)
{
   Problem p = orig;
   sym_environment *env = load(p, true);
   std::vector<std::vector<double> > rhs; /* solved since the last change of */
   std::vector<double> costs;             /* the objective or bounds */
   int before = numFailures;
   double begin = now();

   for (int step = 0; step < opt.steps; step++){
      bool stop = randomInt(1, 100) <= opt.stop;
      if (step > 0){
	 int kind = opt.change == "rhs" ? 0 : opt.change == "obj" ? 6 :
	    opt.change == "bounds" ? 7 : opt.change == "sides" ?
	    10*randomInt(0, 1) : randomInt(0, 10);
	 /* 0-5: rhs, 6: objective, 7: bounds, 8: objective and rhs, 9: none,
	    10: one side of rows (with -change sides, rhs in between) */
	 if (kind <= 5 || kind == 8){
	    changeRhs(orig, p, env);
	 }
	 if (kind == 6 || kind == 8){
	    changeObjective(orig, p, env);
	 }
	 if (kind == 7){
	    changeBounds(orig, p, env);
	 }
	 if (kind == 10){
	    changeSides(orig, p, env);
	 }
	 if ((kind >= 6 && kind <= 8) || kind == 10){
	    rhs.clear();
	    costs.clear();
	 }
      }

      Result cold = solveCold(p, step);
      numSolves++;
      if (p.small){
	 double cost = enumerate(p);
	 check(cold.cost == cost || fabs(cold.cost - cost) <= tolerance(cost), p,
	       step, "solve from scratch, enumeration", cold.cost, cost);
	 cold.cost = cost;
	 cold.known = true;
      }
      numInfeasible += cold.known && cold.cost == INF;
      numUnknown += !cold.known;

#ifdef TEST_DUAL_FUNCTION
      /* The function of the solves before must be a bound for this one */
      if (!rhs.empty() && env->dual_func){
	 double bound = evaluate(p, env, p.rhs);
	 check(bound <= cold.cost + tolerance(cold.cost), p, step, "dual "
	       "function above the next optimal value", bound, cold.cost);
      }
#endif

      double t = now();
      int error = 0;
      if (stop){
	 sym_set_int_param(env, "node_limit", randomInt(1, 6));
	 error = step == 0 ? sym_solve(env) : sym_warm_solve(env);
	 sym_set_int_param(env, "node_limit", -1);
	 warmTime += now() - t;
	 Result stopped = result(p, env);
	 if (error >= 0 && !stopped.known){
	    numStopped++;
#ifdef TEST_DUAL_FUNCTION
	    checkFunction(p, step, env, rhs, costs, cold, true);
#endif
	 }
	 t = now();
	 error = sym_warm_solve(env);
      }else{
	 error = step == 0 ? sym_solve(env) : sym_warm_solve(env);
      }
      warmTime += now() - t;
      check(error >= 0, p, step, "error in a warm solve", error, 0);

      Result warm = result(p, env);
      if (warm.known){
	 double tol = tolerance(cold.cost);
	 check(warm.cost <= cold.cost + tol && (!cold.known ||
	       warm.cost >= cold.cost - tol), p, step, "warm solve", warm.cost,
	       cold.cost);
	 if (!cold.known){
	    cold = warm;
	 }
      }
#ifdef TEST_DUAL_FUNCTION
      checkFunction(p, step, env, rhs, costs, cold, !warm.known);
#endif
      if (warm.known && cold.known){
	 rhs.push_back(p.rhs);
	 costs.push_back(cold.cost);
      }
   }
   if (opt.verbose){
      int leaves = 0, duals = 0, rays = 0;
#ifdef TEST_DUAL_FUNCTION
      if (env->dual_func){
	 leaves = env->dual_func->numLeaves();
	 duals = env->dual_func->numDuals();
	 rays = env->dual_func->numRays();
      }
#endif
      printf("%-36s %6d cols %5d rows %7d leaves %7d duals %6d rays %7.1f s%s\n",
	     p.name.c_str(), p.n, p.m, leaves, duals, rays, now() - begin,
	     numFailures > before ? "  FAILED" : "");
      fflush(stdout);
   }
   sym_close_environment(env);
}

/*===========================================================================*/

int main(int argc, char **argv)
{
   std::vector<const char *> files;

#ifdef _OPENMP
   omp_set_dynamic(FALSE);
   omp_set_num_threads(1);
#endif

   for (int k = 1; k < argc; k++){
      std::string arg = argv[k];
      if (arg == "-random" && k + 1 < argc){
	 opt.numRandom = atoi(argv[++k]);
      }else if (arg == "-only" && k + 1 < argc){
	 opt.only = atoi(argv[++k]);
      }else if (arg == "-steps" && k + 1 < argc){
	 opt.steps = atoi(argv[++k]);
      }else if (arg == "-seed" && k + 1 < argc){
	 opt.seed = atoi(argv[++k]);
      }else if (arg == "-stop" && k + 1 < argc){
	 opt.stop = atoi(argv[++k]);
      }else if (arg == "-change" && k + 1 < argc){
	 opt.change = argv[++k];
      }else if (arg == "-time" && k + 1 < argc){
	 opt.timeLimit = atof(argv[++k]);
      }else if (arg == "-p" && k + 2 < argc){
	 opt.params.push_back(std::make_pair(std::string(argv[k+1]),
					     atoi(argv[k+2])));
	 k += 2;
      }else if (arg == "-write" && k + 1 < argc){
	 opt.writeDir = argv[++k];
      }else if (arg == "-valid"){
	 opt.valid = true;
      }else if (arg == "-exact"){
	 opt.exact = true;
      }else if (arg == "-constant"){
	 opt.constant = true;
      }else if (arg == "-v"){
	 opt.verbose = true;
      }else if (arg[0] != '-'){
	 files.push_back(argv[k]);
      }else{
	 printf("Unknown option %s, see the comment in warmStartTest.cpp\n",
		argv[k]);
	 return 2;
      }
   }
   if (opt.numRandom < 0){
      opt.numRandom = files.empty() ? 100 : 0;
   }

   if (opt.only >= 0){
      opt.numRandom = 1;
   }
   for (int k = 0; k < opt.numRandom; k++){
      Problem p;
      makeRandom(opt.only >= 0 ? opt.only : k, p);
      test(p);
   }
   for (size_t k = 0; k < files.size(); k++){
      Problem p;
      generator.seed(opt.seed);
      if (read(files[k], p)){
	 test(p);
      }else{
	 printf("Can't read %s\n", files[k]);
	 numFailures++;
      }
   }

   printf("warmStartTest: %d problems, %d solves (%d infeasible, %d not solved "
	  "in time, %d stopped first)\n",
	  opt.numRandom + static_cast<int>(files.size()), numSolves,
	  numInfeasible, numUnknown, numStopped);
   printf("  %d checks, %d of them that the bound is tight: %d failed\n",
	  numChecks, numTight, numFailures);
   printf("  seconds: warm solves %.2f, from scratch %.2f, building the dual "
	  "function %.2f, evaluating it %.2f\n", warmTime, coldTime, buildTime,
	  evalTime);
   return numFailures > 0;
}
