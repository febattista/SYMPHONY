/*===========================================================================*/
/*                                                                           */
/* This file is part of the SYMPHONY MILP Solver Framework.                  */
/*                                                                           */
/* SYMPHONY was jointly developed by Ted Ralphs (ted@lehigh.edu) and         */
/* Laci Ladanyi (ladanyi@us.ibm.com).                                        */
/*                                                                           */
/* (c) Copyright 2006-2022 Lehigh University. All Rights Reserved.           */
/*                                                                           */
/* This software is licensed under the Eclipse Public License. Please see    */
/* accompanying file for terms.                                              */
/*                                                                           */
/*===========================================================================*/

#include "CoinPragma.hpp"
#include "CoinHelperFunctions.hpp"
#include "SymConfig.h"

#include <iostream>

#ifdef _OPENMP
#include "omp.h"
#endif

#include "OsiUnitTests.hpp"
#include "OsiSolverInterface.hpp"
#include "OsiSymSolverInterface.hpp"

using namespace OsiUnitTest;

#include "symphony.h"

/* The LP interface tests call internal SYMPHONY functions, which are not
   exported from a Windows DLL, and need the LP compiled into the library */
#if defined(SYM_COMPILE_IN_LP) && !defined(_WIN32)
#define SYM_TEST_LP_INTERFACE
#include <cmath>
#include <cstring>
#include "sym_lp.h"
#if defined(SENSITIVITY_ANALYSIS) && defined(__OSI_CLP__)
#define SYM_TEST_DUAL_RAYS
#include <limits>
#include <vector>
#include "sym_master.h"
#include "DualFunction.hpp"
#endif
#endif

#ifdef SYM_TEST_LP_INTERFACE
/*===========================================================================*/
/* Check the bounds of row 'row' in the LP solver. Use lb = -COIN_DBL_MAX for
   a row without a lower bound */

static bool rowBoundsAre(LPdata *lp_data, int row, double lb, double ub)
{
   OsiSolverInterface *si = lp_data->si;
   if (row >= si->getNumRows()){
      return false;
   }
   double rlb = si->getRowLower()[row], rub = si->getRowUpper()[row];
   bool lb_ok = (lb <= -COIN_DBL_MAX ? rlb <= -si->getInfinity() :
		 fabs(rlb - lb) < 1e-9);
   if (!lb_ok || fabs(rub - ub) >= 1e-9){
      std::cerr << "row " << row << " has bounds [" << rlb << ", " << rub
		<< "], expected [" << lb << ", " << ub << "]" << std::endl;
      return false;
   }
   return true;
}

/*===========================================================================*/
/* SYMPHONY stores a ranged row ('R') of a cut or branching object as
   rhs <= ax <= rhs + range if range >= 0 and as rhs + range <= ax <= rhs
   otherwise. Osi expects rhs to be the upper bound and range to be
   upper - lower. Check that the LP interface translates between the two
   when it changes rows, restores them from their cut data and adds them. */

static void testLpInterfaceRangedRows()
{
   /* One row, 5 <= x0 + x1 <= 8, loaded in Osi's convention */
   int matbeg[3] = {0, 1, 2};
   int matind[2] = {0, 0};
   double matval[2] = {1.0, 1.0};
   double obj[2] = {0.0, 0.0}, lb[2] = {0.0, 0.0}, ub[2] = {10.0, 10.0};
   double rhs[1] = {8.0}, rngval[1] = {3.0};
   char sense[1] = {'R'};
   MIPdesc mip;
   memset(&mip, 0, sizeof(MIPdesc));
   mip.n = 2;
   mip.m = 1;
   mip.nz = 2;
   mip.matbeg = matbeg;
   mip.matind = matind;
   mip.matval = matval;
   mip.obj = obj;
   mip.lb = lb;
   mip.ub = ub;
   mip.rhs = rhs;
   mip.rngval = rngval;
   mip.sense = sense;

   LPdata *lp_data = (LPdata *) calloc(1, sizeof(LPdata));
   open_lp_solver(lp_data);
   lp_data->mip = &mip;
   lp_data->n = mip.n;
   lp_data->m = mip.m;
   lp_data->nz = mip.nz;
   size_lp_arrays(lp_data, FALSE, TRUE, mip.m, mip.n, mip.nz);
   load_lp_prob(lp_data, FALSE, FALSE);
   OSIUNITTEST_ASSERT_ERROR(rowBoundsAre(lp_data, 0, 5.0, 8.0), {},
			    "symphony", "LP interface: load ranged row");

   /* change_row() with both forms of a ranged row */
   change_row(lp_data, 0, 'R', 8.0, -3.0);
   OSIUNITTEST_ASSERT_ERROR(rowBoundsAre(lp_data, 0, 5.0, 8.0), {},
			    "symphony", "LP interface: change_row, range < 0");
   change_row(lp_data, 0, 'R', 2.0, 4.0);
   OSIUNITTEST_ASSERT_ERROR(rowBoundsAre(lp_data, 0, 2.0, 6.0), {},
			    "symphony", "LP interface: change_row, range > 0");

   /* constrain_row_set() restores a row from its cut data */
   cut_data cut;
   memset(&cut, 0, sizeof(cut_data));
   cut.sense = 'R';
   cut.rhs = 8.0;
   cut.range = -3.0;
   lp_data->rows[0].cut = &cut;
   int row = 0;
   constrain_row_set(lp_data, 1, &row);
   OSIUNITTEST_ASSERT_ERROR(rowBoundsAre(lp_data, 0, 5.0, 8.0), {},
			    "symphony",
			    "LP interface: constrain_row_set, range < 0");
   cut.rhs = 5.0;
   cut.range = 3.0;
   constrain_row_set(lp_data, 1, &row);
   OSIUNITTEST_ASSERT_ERROR(rowBoundsAre(lp_data, 0, 5.0, 8.0), {},
			    "symphony",
			    "LP interface: constrain_row_set, range > 0");

   /* add_waiting_rows() adds the rows and then sets the ranges of the
      ranged ones */
   lp_prob *p = (lp_prob *) calloc(1, sizeof(lp_prob));
   p->lp_data = lp_data;
   int ind_x0[1] = {0}, ind_x1[1] = {1}, ind_both[2] = {0, 1};
   double val_one[1] = {1.0}, val_both[2] = {1.0, 1.0};
   cut_data cuts[3];
   waiting_row wrows[3], *wrow_ptrs[3];
   memset(cuts, 0, sizeof(cuts));
   memset(wrows, 0, sizeof(wrows));
   cuts[0].sense = 'R';   /* 2 <= x0 <= 6 */
   cuts[0].rhs = 2.0;
   cuts[0].range = 4.0;
   cuts[1].sense = 'L';   /* x1 <= 9 */
   cuts[1].rhs = 9.0;
   cuts[2].sense = 'R';   /* 5 <= x0 + x1 <= 7 */
   cuts[2].rhs = 7.0;
   cuts[2].range = -2.0;
   wrows[0].matind = ind_x0;
   wrows[0].matval = val_one;
   wrows[0].nzcnt = 1;
   wrows[1].matind = ind_x1;
   wrows[1].matval = val_one;
   wrows[1].nzcnt = 1;
   wrows[2].matind = ind_both;
   wrows[2].matval = val_both;
   wrows[2].nzcnt = 2;
   for (int i = 0; i < 3; i++){
      wrows[i].cut = cuts + i;
      wrow_ptrs[i] = wrows + i;
   }
   add_waiting_rows(p, wrow_ptrs, 3);
   OSIUNITTEST_ASSERT_ERROR(lp_data->m == 4 &&
			    lp_data->si->getNumRows() == 4, {}, "symphony",
			    "LP interface: add_waiting_rows, row count");
   OSIUNITTEST_ASSERT_ERROR(rowBoundsAre(lp_data, 0, 5.0, 8.0), {},
			    "symphony",
			    "LP interface: add_waiting_rows, existing row");
   OSIUNITTEST_ASSERT_ERROR(rowBoundsAre(lp_data, 1, 2.0, 6.0), {},
			    "symphony",
			    "LP interface: add_waiting_rows, range > 0");
   OSIUNITTEST_ASSERT_ERROR(rowBoundsAre(lp_data, 2, -COIN_DBL_MAX, 9.0), {},
			    "symphony",
			    "LP interface: add_waiting_rows, 'L' row");
   OSIUNITTEST_ASSERT_ERROR(rowBoundsAre(lp_data, 3, 5.0, 7.0), {},
			    "symphony",
			    "LP interface: add_waiting_rows, range < 0");

   free(p);
   lp_data->mip = NULL;
   free(lp_data->rows);
   lp_data->rows = NULL;
   free_lp_arrays(lp_data);
   close_lp_solver(lp_data);
   free(lp_data);
}

/*===========================================================================*/
/* A copy of a problem description must not share an array with the original,
   or with another copy, even if the array is empty: each frees its own. */

static void testCopyMipDescEmpty()
{
   int matbeg[3] = {0, 0, 0}, matind[1] = {0};
   double matval[1] = {0.0}, obj[2] = {1.0, -1.0};
   double lb[2] = {0.0, 0.0}, ub[2] = {3.0, 3.0}, rhs[1] = {1.0};
   char is_int[2] = {TRUE, TRUE}, sense[1] = {'L'};

   sym_environment *env = sym_open_environment();
   sym_set_int_param(env, "verbosity", -10);
   sym_explicit_load_problem(env, 2, 1, matbeg, matind, matval, lb, ub, is_int,
			     obj, NULL, sense, rhs, NULL, TRUE);
   MIPdesc *copy1 = sym_create_copy_mip_desc(env);
   MIPdesc *copy2 = sym_create_copy_mip_desc(env);
   bool shared = ((copy1->matind && copy1->matind == copy2->matind) ||
		  (copy1->matval && copy1->matval == copy2->matval));
   OSIUNITTEST_ASSERT_ERROR(!shared, {}, "symphony",
			    "copy of a problem without nonzeros");
   if (!shared){
      free_mip_desc(copy1);
      free_mip_desc(copy2);
   }
   free(copy1);
   free(copy2);
   sym_close_environment(env);
}
#endif

#ifdef SYM_TEST_DUAL_RAYS
/*===========================================================================*/
/* Does the dual ray prove that no x with clb <= x <= cub and
   rlb <= Ax <= rub exists? It does if the dual objective grows along it. A is
   dense and stored by columns. */

static bool provesInfeasibility(int m, int n, const double *a,
				const double *rlb, const double *rub,
				const double *clb, const double *cub,
				const double *ray)
{
   double growth = 0.0;
   for (int i = 0; i < m; i++){
      if (ray[i] != 0.0){
	 growth += ray[i]*(ray[i] > 0.0 ? rlb[i] : rub[i]);
      }
   }
   for (int j = 0; j < n; j++){
      double d = 0.0;
      for (int i = 0; i < m; i++){
	 d -= ray[i]*a[j*m + i];
      }
      growth += d*(d > 0.0 ? clb[j] : cub[j]);
   }
   return growth > 1e-6;
}

/*===========================================================================*/

static LPdata *loadTestLp(MIPdesc *mip)
{
   LPdata *lp_data = (LPdata *) calloc(1, sizeof(LPdata));
   open_lp_solver(lp_data);
   lp_data->mip = mip;
   lp_data->n = mip->n;
   lp_data->m = mip->m;
   lp_data->nz = mip->nz;
   size_lp_arrays(lp_data, FALSE, TRUE, mip->m, mip->n, mip->nz);
   load_lp_prob(lp_data, FALSE, FALSE);
   /* the slacks are computed from the rows' cut data, which don't exist */
   free(lp_data->slacks);
   lp_data->slacks = NULL;
   return lp_data;
}

static void freeTestLp(LPdata *lp_data)
{
   lp_data->mip = NULL;
   free(lp_data->rows);
   lp_data->rows = NULL;
   free_lp_arrays(lp_data);
   close_lp_solver(lp_data);
   free(lp_data);
}

/*===========================================================================*/
/* get_dual_ray() on an LP with rows of all types and different scales. Clp
   masters of 2022 to 2026 return a wrong ray for it (coin-or/Clp#286). */

static void testDualRay()
{
   int matbeg[5] = {0, 4, 8, 12, 16};
   int matind[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
   double matval[16] = {3, 400, 20, -3000, -2, 500, 20, 5000,
			1, 600, 90, -4000, 9, -300, 40, 2000};
   double obj[4] = {3, -5, -4, -5};
   double lb[4] = {0, 0, 0, 0}, ub[4] = {5, 4, 5, 4};
   char sense[4] = {'L', 'G', 'E', 'R'};
   double rhs[4] = {21, 4800, 400, 0}, rngval[4] = {0, 0, 0, 4000};
   double rlb[4] = {-1e20, 4800, 400, -4000}, rub[4] = {21, 1e20, 400, 0};
   MIPdesc mip;
   memset(&mip, 0, sizeof(MIPdesc));
   mip.n = 4;
   mip.m = 4;
   mip.nz = 16;
   mip.matbeg = matbeg;
   mip.matind = matind;
   mip.matval = matval;
   mip.obj = obj;
   mip.lb = lb;
   mip.ub = ub;
   mip.rhs = rhs;
   mip.rngval = rngval;
   mip.sense = sense;

   LPdata *lp_data = loadTestLp(&mip);
   int iterd;
   OSIUNITTEST_ASSERT_ERROR(initial_lp_solve(lp_data, &iterd) == LP_OPTIMAL &&
			    !get_dual_ray(lp_data), {}, "symphony",
			    "dual ray: none for a feasible LP");

   ub[0] = 0.0;
   change_ub(lp_data, 0, ub[0]);
   OSIUNITTEST_ASSERT_ERROR(dual_simplex(lp_data, &iterd) == LP_D_UNBOUNDED &&
			    get_dual_ray(lp_data) &&
			    provesInfeasibility(4, 4, matval, rlb, rub, lb, ub,
						lp_data->raysol), {},
			    "symphony", "dual ray: infeasible LP");

   ub[0] = 5.0;
   change_ub(lp_data, 0, ub[0]);
   OSIUNITTEST_ASSERT_ERROR(!get_dual_ray(lp_data), {}, "symphony",
			    "dual ray: none after the LP became feasible");

   freeTestLp(lp_data);
}

/*===========================================================================*/
/* get_dual_ray() on an LP that is infeasible only by 2e-4 once x_0 is fixed
   at 0. Clp finds that it is infeasible, but has no ray. */

static void testDualRaySmallInfeasibility()
{
   int matbeg[4] = {0, 3, 6, 9};
   int matind[9] = {0, 1, 2, 0, 1, 2, 0, 1, 2};
   double matval[9] = {7, -2, -2, 8, 4, 1, 2, 1, 2};
   double obj[3] = {9, 5, 8}, lb[3] = {0, 0, 0}, ub[3] = {1, 1, 1};
   char sense[3] = {'G', 'L', 'L'};
   double rhs[3] = {8.0002, 4, 3}, rngval[3] = {0, 0, 0};
   double rlb[3] = {8.0002, -1e20, -1e20}, rub[3] = {1e20, 4, 3};
   MIPdesc mip;
   memset(&mip, 0, sizeof(MIPdesc));
   mip.n = 3;
   mip.m = 3;
   mip.nz = 9;
   mip.matbeg = matbeg;
   mip.matind = matind;
   mip.matval = matval;
   mip.obj = obj;
   mip.lb = lb;
   mip.ub = ub;
   mip.rhs = rhs;
   mip.rngval = rngval;
   mip.sense = sense;

   LPdata *lp_data = loadTestLp(&mip);
   int iterd, first = initial_lp_solve(lp_data, &iterd);
   ub[0] = 0.0;
   change_ub(lp_data, 0, ub[0]);
   OSIUNITTEST_ASSERT_ERROR(first == LP_OPTIMAL &&
			    dual_simplex(lp_data, &iterd) == LP_D_UNBOUNDED &&
			    get_dual_ray(lp_data) &&
			    provesInfeasibility(3, 3, matval, rlb, rub, lb, ub,
						lp_data->raysol), {},
			    "symphony", "dual ray: small infeasibility");
   freeTestLp(lp_data);
}

/*===========================================================================*/
/* The integer program of testTreeRays(): 6 leaves, 5 of them infeasible */

static const int tree_m = 3, tree_n = 4;
static double tree_matval[12] = {12, 1200, 100, 6, 400, 40,
				 6, 700, 130, 4, 1400, 40};
static double tree_rlb[3] = {-1e20, -1e20, 390}, tree_rub[3] = {20, 6700, 400};

/* Check the rays of the leaves below node, whose column bounds are clb and
   cub, and that copy has the same duals and rays. Returns the number of rays
   or -1 if something is wrong. */

static int checkTreeRays(const bc_node *node, const bc_node *copy,
			 const std::vector<double> &clb,
			 const std::vector<double> &cub)
{
   const branch_obj *bobj = &node->bobj;
   int rays = 0;

   if (!node->duals || !copy->duals || !node->rays != !copy->rays ||
       memcmp(node->duals, copy->duals, tree_m*sizeof(double)) ||
       (node->rays &&
	memcmp(node->rays, copy->rays, tree_m*sizeof(double)))){
      return -1;
   }
   if (bobj->child_num == 0){
      if (!node->rays){
	 return 0;
      }
      return provesInfeasibility(tree_m, tree_n, tree_matval, tree_rlb,
				 tree_rub, &clb[0], &cub[0], node->rays) ?
	 1 : -1;
   }
   for (int i = 0; i < bobj->child_num; i++){
      std::vector<double> lb(clb), ub(cub);
      if (bobj->sense[i] != 'L'){
	 lb[bobj->name] = bobj->rhs[i];
      }
      if (bobj->sense[i] != 'G'){
	 ub[bobj->name] = bobj->rhs[i];
      }
      int child_rays = checkTreeRays(node->children[i], copy->children[i],
				     lb, ub);
      if (child_rays < 0){
	 return -1;
      }
      rays += child_rays;
   }
   return rays;
}

/*===========================================================================*/
/* The rays kept in the branch-and-bound tree and in a copy of it */

static void testTreeRays()
{
   int matbeg[5] = {0, 3, 6, 9, 12};
   int matind[12] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
   double obj[4] = {-19, -7, -9, -15};
   double lb[4] = {0, 0, 0, 0}, ub[4] = {2, 2, 4, 2};
   char is_int[4] = {TRUE, TRUE, TRUE, TRUE};
   char sense[3] = {'L', 'L', 'R'};
   double rhs[3] = {20, 6700, 400}, rngval[3] = {0, 0, 10};

   sym_environment *env = sym_open_environment();
   sym_set_int_param(env, "verbosity", -2);
   sym_explicit_load_problem(env, tree_n, tree_m, matbeg, matind, tree_matval,
			     lb, ub, is_int, obj, NULL, sense, rhs, rngval,
			     TRUE);
   sym_set_int_param(env, "keep_warm_start", TRUE);
   sym_set_int_param(env, "sensitivity_analysis", TRUE);
   sym_set_int_param(env, "sensitivity_rhs", TRUE);
   sym_set_int_param(env, "generate_cgl_cuts", FALSE);
   sym_set_int_param(env, "prep_level", -1);
   sym_set_int_param(env, "do_primal_heuristic", FALSE);
   sym_solve(env);
   OSIUNITTEST_ASSERT_ERROR(sym_is_proven_optimal(env), {}, "symphony",
			    "tree rays: solve");

   warm_start_desc *ws = sym_get_warm_start(env, FALSE);
   warm_start_desc *copy = sym_create_copy_warm_start(ws);
   OSIUNITTEST_ASSERT_ERROR(checkTreeRays(ws->rootnode, copy->rootnode,
					  std::vector<double>(lb, lb + tree_n),
					  std::vector<double>(ub, ub + tree_n))
			    > 0, {}, "symphony",
			    "tree rays: rays in the tree and in its copy");
   sym_delete_warm_start(copy);
   sym_delete_warm_start(ws);
   sym_close_environment(env);
}

/*===========================================================================*/
/* The value of a dual function from the pieces of its leaves */

static double leafFunction(const DualFunction &f, const double *b)
{
   const double inf = std::numeric_limits<double>::infinity();
   std::vector<DualFunction::Piece> pieces;
   std::vector<double> y(f.numRows());
   double value = inf;

   for (int leaf = 0; leaf < f.numLeaves(); leaf++){
      double bound = -inf;
      f.leafPieces(leaf, pieces);
      for (size_t k = 0; k < pieces.size(); k++){
	 double v = pieces[k].alpha;
	 f.multipliers(pieces[k].isRay, pieces[k].number, y.data());
	 for (int i = 0; i < f.numRows(); i++){
	    v += y[i]*b[i];
	 }
	 if (!pieces[k].isRay){
	    bound = std::max(bound, v);
	 }else if (v > 1e-7){
	    bound = inf;
	 }
      }
      value = std::min(value, bound);
   }
   return value;
}

/*===========================================================================*/

static bool piecesAre(const DualFunction &f, int leaf, size_t num,
		      const DualFunction::Piece *expected)
{
   std::vector<DualFunction::Piece> pieces;

   f.leafPieces(leaf, pieces);
   bool ok = pieces.size() == num;
   for (size_t k = 0; k < num && ok; k++){
      ok = pieces[k].isRay == expected[k].isRay &&
	 pieces[k].number == expected[k].number &&
	 fabs(pieces[k].alpha - expected[k].alpha) < 1e-9;
   }
   if (!ok){
      for (size_t k = 0; k < pieces.size(); k++){
	 std::cerr << "leaf " << leaf << ": "
		   << (pieces[k].isRay ? "ray " : "dual ") << pieces[k].number
		   << ", alpha " << pieces[k].alpha << std::endl;
      }
   }
   return ok;
}

/*===========================================================================*/
/* The class DualFunction, without SYMPHONY:
      min 3x + 5y   s.t.   2x + 4y >= b0,  x + y <= b1,  0 <= x <= 4,  0 <= y */

static void testDualFunctionClass()
{
   const double inf = std::numeric_limits<double>::infinity();
   const int start[3] = {0, 2, 4}, index[4] = {0, 1, 0, 1};
   const double value[4] = {2, 1, 4, 1}, cost[2] = {3, 5};
   const double lower[2] = {0, 0}, upper[2] = {4, 1e20}, range[2] = {0, 0};
   const char isInteger[2] = {TRUE, TRUE}, sense[2] = {'G', 'L'};
   DualFunction f(2, 2, start, index, value, cost, lower, upper, isInteger,
		  sense, range, 1e20);

   const double dual0[2] = {1.25, 0}, dual1[2] = {1.5, 0};
   const double close[2] = {1.25 - 1e-13, -1e-14}, notClose[2] = {1.25001, 0};
   const double wrongSign[2] = {1.25, 0.5}, notFinite[2] = {inf, 0};
   OSIUNITTEST_ASSERT_ERROR(f.addDual(dual0) == 0 && f.addDual(dual1) == 1 &&
			    f.addDual(notClose) == 2 &&
			    f.addDual(dual0) == 0 && f.addDual(dual1) == 1 &&
			    f.addDual(close) == 0 &&
			    f.addDual(wrongSign) == 0 &&
			    f.addDual(notFinite) == -1 && f.numDuals() == 3,
			    {}, "symphony", "DualFunction: unique duals");

   const double ray0[2] = {1, -4}, ray0Scaled[2] = {250, -1000};
   const double ray1[2] = {1, 0}, zero[2] = {0, 0}, noSign[2] = {-1, 1};
   OSIUNITTEST_ASSERT_ERROR(f.addRay(ray0) == 0 && f.addRay(ray1) == 1 &&
			    f.addRay(ray0Scaled) == 0 && f.addRay(zero) == -1 &&
			    f.addRay(noSign) == -1 && f.numRays() == 2, {},
			    "symphony", "DualFunction: unique rays");

   /* The leaves are y <= 1 and y >= 2. The duals give the bounds
      1.25b0 at both and 1.5b0 - 1 at the first one, rounded up to an integer.
      The rays prove infeasibility if b0 > 4b1, and if b0 > 12 at the first. */
   const double b[5][2] = {{5, 4}, {6, 4}, {13, 4}, {16, 4}, {17, 4}};
   const double expected[5] = {7, 8, 17, 20, inf};
   OSIUNITTEST_ASSERT_ERROR(f.evaluate(b[0]) == -inf, {}, "symphony",
			    "DualFunction: no bound without a tree");
   for (int withDuals = 1; withDuals >= 0; withDuals--){
      f.beginTree();
      f.addNode(-1, -1, 0, 0, withDuals ? 0 : -1, -1);
      f.addNode(0, 1, 0, 1, withDuals ? 1 : -1, withDuals ? 1 : -1);
      f.addNode(0, 1, 2, 1e20, withDuals ? 0 : -1, -1);
      f.endTree();
      for (int k = 0; k < 5; k++){
	 double bound = f.evaluate(b[k]);
	 OSIUNITTEST_ASSERT_ERROR(bound == expected[k] ||
				  fabs(bound - expected[k]) < 1e-6,
				  std::cerr << "rhs " << k << ": " << bound
				  << std::endl, "symphony",
				  "DualFunction: value");
      }
   }

   /* The leaves keep what was found there or above when that was a leaf */
   DualFunction g(2, 2, start, index, value, cost, lower, upper, isInteger,
		  sense, range, 1e20);
   DualFunction h(g);
   const DualFunction::Piece first[1] = {{false, 0, 0}};
   double y[2];
   g.addDual(dual0);
   g.addDual(dual1);
   g.addDual(notClose);
   g.addRay(ray1);
   g.multipliers(false, 1, y);
   OSIUNITTEST_ASSERT_ERROR(g.numLeaves() == 0 && y[0] == 1.5 && y[1] == 0, {},
			    "symphony", "DualFunction: get a dual");
   /* The root is a leaf */
   g.beginTree();
   g.addNode(-1, -1, 0, 0, 0, -1);
   g.endTree();
   OSIUNITTEST_ASSERT_ERROR(g.numLeaves() == 1 && piecesAre(g, 0, 1, first),
			    {}, "symphony", "DualFunction: pieces of the root");
   /* Branch on y; the new dual of the root isn't one of a leaf */
   const DualFunction::Piece both[3] = {{false, 1, -1}, {true, 0, -12},
					{false, 0, 0}};
   g.beginTree();
   g.addNode(-1, -1, 0, 0, 2, -1);
   g.addNode(0, 1, 0, 1, 1, 0);
   g.addNode(0, 1, 2, 1e20, -1, -1);
   g.endTree();
   OSIUNITTEST_ASSERT_ERROR(g.numLeaves() == 2 && piecesAre(g, 0, 3, both) &&
			    piecesAre(g, 1, 1, first), {}, "symphony",
			    "DualFunction: pieces of new leaves");
   /* Branch on x at the first leaf and find other duals */
   const DualFunction::Piece left[3] = {{false, 0, 0}, {false, 1, -1},
					{true, 0, -6}};
   const DualFunction::Piece right[4] = {{false, 2, 0.99992},
					 {false, 1, -1}, {true, 0, -12},
					 {false, 0, 1}};
   g.beginTree();
   g.addNode(-1, -1, 0, 0, -1, -1);
   g.addNode(0, 1, 0, 1, -1, -1);
   g.addNode(1, 0, 0, 1, 0, -1);
   g.addNode(1, 0, 2, 4, 2, -1);
   g.addNode(0, 1, 2, 1e20, -1, -1);
   g.endTree();
   OSIUNITTEST_ASSERT_ERROR(g.numLeaves() == 3 && piecesAre(g, 0, 3, left) &&
			    piecesAre(g, 1, 4, right) &&
			    piecesAre(g, 2, 1, first), {}, "symphony",
			    "DualFunction: pieces after branching again");
   /* Nothing was found at the second leaf: it gets the root's dual */
   h.addDual(dual0);
   h.addDual(dual1);
   h.addRay(ray1);
   h.beginTree();
   h.addNode(-1, -1, 0, 0, 0, -1);
   h.addNode(0, 1, 0, 1, 1, 0);
   h.addNode(0, 1, 2, 1e20, -1, -1);
   h.endTree();
   OSIUNITTEST_ASSERT_ERROR(piecesAre(h, 1, 1, first), {}, "symphony",
			    "DualFunction: dual of the closest node above");

   /* A node with lower > upper is infeasible and isn't a leaf */
   DualFunction e(2, 2, start, index, value, cost, lower, upper, isInteger,
		  sense, range, 1e20);
   e.addDual(dual0);
   for (int feasible = 1; feasible >= 0; feasible--){
      e.beginTree();
      e.addNode(-1, -1, 0, 0, 0, -1);
      e.addNode(0, 0, 0, feasible ? 4 : -1, -1, -1);
      e.addNode(0, 0, 5, 4, -1, -1);
      e.addNode(2, 1, 0, 1, -1, -1);
      e.addNode(2, 1, 2, 1e20, -1, -1);
      e.endTree();
      OSIUNITTEST_ASSERT_ERROR(e.numLeaves() == feasible &&
			       e.evaluate(b[0]) == (feasible ? 7 : inf), {},
			       "symphony", "DualFunction: empty nodes");
   }

   /* Two children with the same bounds keep their own duals */
   const DualFunction::Piece second[1] = {{false, 1, -1}};
   DualFunction s(2, 2, start, index, value, cost, lower, upper, isInteger,
		  sense, range, 1e20);
   s.addDual(dual0);
   s.addDual(dual1);
   for (int withDuals = 1; withDuals >= 0; withDuals--){
      s.beginTree();
      s.addNode(-1, -1, 0, 0, -1, -1);
      s.addNode(0, 1, 0, 1, withDuals ? 0 : -1, -1);
      s.addNode(0, 1, 0, 1, withDuals ? 1 : -1, -1);
      s.endTree();
      OSIUNITTEST_ASSERT_ERROR(piecesAre(s, 0, 1, first) &&
			       piecesAre(s, 1, 1, second), {}, "symphony",
			       "DualFunction: children with the same bounds");
   }

   DualFunction same(2, 2, start, index, value, cost, lower, upper, isInteger,
		     sense, range, 1e20);
   DualFunction other(2, 2, start, index, value, lower, lower, upper,
		      isInteger, sense, range, 1e20);
   OSIUNITTEST_ASSERT_ERROR(f.sameProblem(same) && !f.sameProblem(other), {},
			    "symphony", "DualFunction: same problem");

   /* The range of a row can have rounding errors */
   const char ranged[2] = {'R', 'R'};
   const double range0[2] = {0.3, 1e20}, range1[2] = {0.7 - 0.4, 1.0001e20};
   const double range2[2] = {0.3001, 1e20};
   DualFunction r0(2, 2, start, index, value, cost, lower, upper, isInteger,
		   ranged, range0, 1e20);
   DualFunction r1(2, 2, start, index, value, cost, lower, upper, isInteger,
		   ranged, range1, 1e20);
   DualFunction r2(2, 2, start, index, value, cost, lower, upper, isInteger,
		   ranged, range2, 1e20);
   OSIUNITTEST_ASSERT_ERROR(range0[0] != range1[0] && r0.sameProblem(r1) &&
			    !r0.sameProblem(r2), {}, "symphony",
			    "DualFunction: same ranges");

   /* A large value is still rounded up to the next integer */
   const double largeCost[2] = {3000000, 5000003}, dual[2] = {1250000.1, 0};
   DualFunction large(2, 2, start, index, value, largeCost, lower, upper,
		      isInteger, sense, range, 1e20);
   large.beginTree();
   large.addNode(-1, -1, 0, 0, large.addDual(dual), -1);
   large.endTree();
   OSIUNITTEST_ASSERT_ERROR(large.evaluate(b[0]) == 6250001, {}, "symphony",
			    "DualFunction: rounding of a large value");
}

/*===========================================================================*/
/* The integer program of testDualFunction(), in the minimization sense */

static const int df_m = 4, df_n = 4;
static int df_matbeg[5] = {0, 4, 8, 12, 16};
static int df_matind[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
static double df_matval[16] = {6, 3, 1, 2, 5, 8, 1, 1, 7, 2, 1, -1, 4, 5, 1, 1};
static double df_lb[4] = {0, 0, -1, 0}, df_ub[4] = {3, 2, 2, 3};
static double df_rngval[4] = {0, 0, 3, 0};
static char df_sense[5] = "LGRE";

/* The optimal value by enumeration, or SYM_INFINITY */

static double dfOptimum(const double *cost, const double *rhs)
{
   double best = SYM_INFINITY, x[4];
   for (x[0] = df_lb[0]; x[0] <= df_ub[0]; x[0]++){
      for (x[1] = df_lb[1]; x[1] <= df_ub[1]; x[1]++){
	 for (x[2] = df_lb[2]; x[2] <= df_ub[2]; x[2]++){
	    for (x[3] = df_lb[3]; x[3] <= df_ub[3]; x[3]++){
	       double act[4] = {0, 0, 0, 0}, obj = 0;
	       for (int j = 0; j < df_n; j++){
		  obj += cost[j]*x[j];
		  for (int i = 0; i < df_m; i++){
		     act[i] += df_matval[j*df_m + i]*x[j];
		  }
	       }
	       if (act[0] <= rhs[0] && act[1] >= rhs[1] && act[2] <= rhs[2] &&
		   act[2] >= rhs[2] - df_rngval[2] && act[3] == rhs[3] &&
		   obj < best){
		  best = obj;
	       }
	    }
	 }
      }
   }
   return best;
}

/*===========================================================================*/
/* Create the dual function, update it after warm solves with other right hand
   sides, evaluate, copy and delete it. objSense is 1 or -1 for a maximization
   problem, which has the objective -cost. If exact, leaves aren't pruned until
   their bound is as large as the best solution (the costs are integer, so by
   default a bound up to 1 smaller is enough). */

static void testDualFunction(double objSense, bool exact)
{
   const int numRhs = 7;
   double rhs[numRhs][4] = {{25, 14, 5, 4}, {17, 17, 4, 3}, {25, 21, 7, 6},
			    {9, 17, 4, 3}, {14, 6, 2, 1}, {25, 11, 6, 7},
			    {30, 9, 6, 2}};
   double cost[4] = {7, 11, 4, 5}, obj[4], constant = -3*objSense, value;
   char is_int[4] = {TRUE, TRUE, TRUE, TRUE};
   int numInfeasible = 0;

   for (int j = 0; j < df_n; j++){
      obj[j] = objSense*cost[j];
   }

   sym_environment *env = sym_open_environment();
   sym_set_int_param(env, "verbosity", -2);
   sym_explicit_load_problem(env, df_n, df_m, df_matbeg, df_matind, df_matval,
			     df_lb, df_ub, is_int, obj, NULL, df_sense, rhs[0],
			     df_rngval, TRUE);
   sym_set_obj_sense(env, static_cast<int>(objSense));
   sym_set_dbl_param(env, "obj_offset", constant);
   sym_set_int_param(env, "max_active_nodes", 1);
   OSIUNITTEST_ASSERT_ERROR(sym_build_dual_func(env) ==
			    FUNCTION_TERMINATED_ABNORMALLY &&
			    sym_evaluate_dual_function(env, rhs[0], df_m,
						       &value) ==
			    FUNCTION_TERMINATED_ABNORMALLY, {}, "symphony",
			    "dual function: error before a solve");
   sym_set_int_param(env, "keep_dual_function_description", TRUE);
   if (exact){
      sym_set_dbl_param(env, "granularity", 2e-7);
   }

   for (int t = 0; t < numRhs; t++){
      if (t == 0){
	 sym_solve(env);
      }else{
	 sym_set_row_upper(env, 0, rhs[t][0]);
	 sym_set_row_lower(env, 1, rhs[t][1]);
	 sym_set_row_upper(env, 2, rhs[t][2]);
	 sym_set_row_lower(env, 2, rhs[t][2] - df_rngval[2]);
	 sym_set_row_upper(env, 3, rhs[t][3]);
	 sym_set_row_lower(env, 3, rhs[t][3]);
	 sym_warm_solve(env);
      }
      double optimum = dfOptimum(cost, rhs[t]);
      numInfeasible += optimum == SYM_INFINITY;
      OSIUNITTEST_ASSERT_ERROR((optimum == SYM_INFINITY ?
				sym_is_proven_primal_infeasible(env) :
				sym_is_proven_optimal(env)) &&
			       sym_build_dual_func(env) ==
			       FUNCTION_TERMINATED_NORMALLY, {}, "symphony",
			       "dual function: solve and build");
      /* tight for the right hand sides so far, and valid for all others */
      for (int k = 0; k < numRhs; k++){
	 int size = k == t ? 0 : df_m; /* 0: that of the problem is used */
	 optimum = dfOptimum(cost, rhs[k]);
	 if (optimum < SYM_INFINITY){
	    optimum += objSense*constant;
	 }
	 value = 0;
	 OSIUNITTEST_ASSERT_ERROR(sym_evaluate_dual_function(env, rhs[k], size,
							     &value) ==
				  FUNCTION_TERMINATED_NORMALLY &&
				  (k <= t ?
				   fabs(objSense*value - optimum) < 1e-5 :
				   objSense*value <= optimum + 1e-5),
				  std::cerr << "after solve " << t << ", rhs "
				  << k << ": " << value << ", optimum "
				  << objSense*optimum << std::endl, "symphony",
				  "dual function: tight and valid bounds");
	 /* the same for the pieces of the leaves, if the solves were exact */
	 optimum = dfOptimum(cost, rhs[k]);
	 value = std::min(leafFunction(*env->dual_func, rhs[k]), SYM_INFINITY);
	 OSIUNITTEST_ASSERT_ERROR(value <= optimum + 1e-5 &&
				  (k > t || !exact || value >= optimum - 1e-5),
				  std::cerr << "after solve " << t << ", rhs "
				  << k << ": " << value << ", optimum "
				  << optimum << std::endl, "symphony",
				  "dual function: bounds from the leaves");
      }
   }
   OSIUNITTEST_ASSERT_ERROR(numInfeasible > 0 && numInfeasible < numRhs - 1, {},
			    "symphony", "dual function: feasible and infeasible");
   OSIUNITTEST_ASSERT_ERROR(sym_evaluate_dual_function(env, rhs[0], df_m + 1,
						       &value) ==
			    FUNCTION_TERMINATED_ABNORMALLY, {}, "symphony",
			    "dual function: error if the rhs is too long");

   /* A copy has its own function */
   sym_environment *copy = sym_create_copy_environment(env);
   double copyValue = 0;
   sym_evaluate_dual_function(env, rhs[0], df_m, &value);
   OSIUNITTEST_ASSERT_ERROR(sym_delete_dual_func(env) ==
			    FUNCTION_TERMINATED_NORMALLY &&
			    sym_evaluate_dual_function(env, rhs[0], df_m,
						       &copyValue) ==
			    FUNCTION_TERMINATED_ABNORMALLY &&
			    sym_evaluate_dual_function(copy, rhs[0], df_m,
						       &copyValue) ==
			    FUNCTION_TERMINATED_NORMALLY && value == copyValue,
			    {}, "symphony", "dual function: copy and delete");
   sym_close_environment(copy);

   /* With another objective, the duals of the old one aren't used */
   OSIUNITTEST_ASSERT_ERROR(sym_build_dual_func(env) ==
			    FUNCTION_TERMINATED_NORMALLY, {}, "symphony",
			    "dual function: build again");
   cost[0] = 2;
   sym_set_obj_coeff(env, 0, objSense*cost[0]);
   sym_solve(env);
   sym_build_dual_func(env);
   sym_evaluate_dual_function(env, NULL, 0, &value);
   OSIUNITTEST_ASSERT_ERROR(fabs(objSense*value - objSense*constant -
				 dfOptimum(cost, rhs[numRhs - 1])) < 1e-5, {},
			    "symphony", "dual function: other objective");
   sym_close_environment(env);
}

/*===========================================================================*/
/* The parameter sets the others that the dual function needs */

static void testDualFunctionParameter()
{
   sym_environment *env = sym_open_environment();
   int value = 0;

   sym_set_int_param(env, "keep_dual_function_description", TRUE);
   OSIUNITTEST_ASSERT_ERROR(sym_get_int_param(env,
					      "keep_dual_function_description",
					      &value) == 0 && value == TRUE &&
			    env->par.tm_par.sensitivity_analysis &&
			    env->par.tm_par.sensitivity_rhs &&
			    !env->par.lp_par.cgl.generate_cgl_cuts &&
			    !env->par.lp_par.do_reduced_cost_fixing &&
			    env->par.prep_par.level == 2, {}, "symphony",
			    "dual function: parameters");
   sym_close_environment(env);
}

/*===========================================================================*/
/* A problem with >= rows: the preprocessing solves a copy of it with <= rows */

static void testDualFunctionPresolve()
{
   int matbeg[6] = {0, 2, 4, 6, 8, 10};
   int matind[10] = {0, 1, 1, 2, 0, 2, 0, 1, 1, 2};
   double matval[10] = {3, 2, 5, 3, 2, 4, 4, 1, 3, 2};
   double obj[5] = {7, 11, 9, 8, 6}, rhs[3] = {11, 13, 10};
   double lb[5] = {0, 0, 0, 0, 0}, ub[5] = {3, 3, 3, 3, 3};
   double rngval[3] = {0, 0, 0}, value = 0, optimum = 0;
   char is_int[5] = {TRUE, TRUE, TRUE, TRUE, TRUE}, sense[4] = "GGG";

   sym_environment *env = sym_open_environment();
   sym_set_int_param(env, "verbosity", -2);
   sym_explicit_load_problem(env, 5, 3, matbeg, matind, matval, lb, ub, is_int,
			     obj, NULL, sense, rhs, rngval, TRUE);
   sym_set_int_param(env, "keep_dual_function_description", TRUE);
   sym_solve(env);
   sym_get_obj_val(env, &optimum);
   OSIUNITTEST_ASSERT_ERROR(sym_is_proven_optimal(env) &&
			    sym_build_dual_func(env) ==
			    FUNCTION_TERMINATED_NORMALLY &&
			    sym_evaluate_dual_function(env, rhs, 3, &value) ==
			    FUNCTION_TERMINATED_NORMALLY &&
			    fabs(value - optimum) < 1e-5,
			    std::cerr << "value " << value << ", optimum "
			    << optimum << std::endl, "symphony",
			    "dual function: >= rows and preprocessing");
   sym_close_environment(env);
}
#endif

/*===========================================================================*/
/* A small problem with at most 4 columns, all integer, and 5 rows, for the
   tests of preprocessing. The matrix is dense and stored by rows. */

struct PrepProblem {
   int n, m;
   double obj[4], lb[4], ub[4];
   double mat[5][4];
   char sense[5];
   double rhs[5], rngval[5];
};

/* Solve the problem at the given prep_level, and check that it is infeasible
   or that its solution is feasible and has the value optval */

static bool prepResultIs(PrepProblem p, int prep_level,
			 int generate_cgl_cuts, bool feasible, double optval)
{
   int matbeg[5], matind[20], nz = 0;
   double matval[20], x[4], value = 0.0;
   char is_int[4] = {TRUE, TRUE, TRUE, TRUE};
   for (int j = 0; j < p.n; j++){
      matbeg[j] = nz;
      for (int i = 0; i < p.m; i++){
	 if (p.mat[i][j] != 0.0){
	    matind[nz] = i;
	    matval[nz++] = p.mat[i][j];
	 }
      }
   }
   matbeg[p.n] = nz;

   sym_environment *env = sym_open_environment();
   sym_set_int_param(env, "verbosity", -10);
   sym_explicit_load_problem(env, p.n, p.m, matbeg, matind, matval, p.lb, p.ub,
			     is_int, p.obj, NULL, p.sense, p.rhs, p.rngval,
			     TRUE);
   sym_set_int_param(env, "prep_level", prep_level);
   sym_set_int_param(env, "generate_cgl_cuts", generate_cgl_cuts);
   sym_solve(env);
   int status = sym_get_status(env);
   bool ok = (status == (feasible ? TM_OPTIMAL_SOLUTION_FOUND :
			 TM_NO_SOLUTION));
   if (ok && feasible){
      sym_get_obj_val(env, &value);
      sym_get_col_solution(env, x);
      double cost = 0.0;
      for (int j = 0; j < p.n; j++){
	 cost += p.obj[j]*x[j];
	 ok = ok && x[j] >= p.lb[j] - 1e-6 && x[j] <= p.ub[j] + 1e-6;
      }
      for (int i = 0; i < p.m; i++){
	 double act = 0.0;
	 for (int j = 0; j < p.n; j++){
	    act += p.mat[i][j]*x[j];
	 }
	 double up = p.sense[i] == 'G' ? 1e20 : p.rhs[i];
	 double lo = p.sense[i] == 'L' ? -1e20 : p.rhs[i] - p.rngval[i];
	 ok = ok && act >= lo - 1e-6 && act <= up + 1e-6;
      }
      ok = ok && value >= optval - 1e-6 && value <= optval + 1e-6 &&
	 cost >= optval - 1e-6 && cost <= optval + 1e-6;
   }
   if (!ok){
      std::cerr << "prep_level " << prep_level << ": status " << status
		<< ", value " << value << std::endl;
   }
   sym_close_environment(env);
   return ok;
}

/*===========================================================================*/
/* Problems that preprocessing got wrong or crashed on, compared with
   prep_level 0. */

static void testPreprocessing()
{
   const int levels[2] = {0, 5};

   /* Row 1 implies x0 <= -5, below its lower bound */
   const PrepProblem crossed_bounds = {4, 3,
      {6, -15, -17, 1}, {-3, -1, 0, 3}, {-1, 0, 3, 3},
      {{-3, 0, 0, 10}, {5, -2, 1, 5}, {-7, -7, -6, 4}},
      {'G', 'R', 'E'}, {28, -7, 29}, {0, 1, 0}};
   /* The conflict graph fixes x0 = x1 = 1, which violates row 3 */
   const PrepProblem violated_clique = {4, 4,
      {13, 14, 16, -16}, {0, 0, -1, 0}, {1, 1, 2, 2},
      {{4, 13, 4, -2}, {0, -8, -9, -6}, {7, 0, -2, 0}, {-3, 6, 0, 0}},
      {'G', 'L', 'E', 'L'}, {17, -5, 7, 1}, {0, 0, 0, 0}};
   /* The bounds improved for a row make the row redundant */
   const PrepProblem redundant_row = {4, 4,
      {12, 2, 14, -18}, {0, 0, 0, 0}, {1, 3, 1, 2},
      {{-1, 12, 5, 6}, {12, -6, 13, -5}, {3, 0, 1, -8}, {0, -1, -9, 14}},
      {'L', 'E', 'G', 'G'}, {31, -3, -17, 17}, {0, 0, 0, 0}};
   /* All columns are fixed, and a ranged row without nonzeros is violated */
   const PrepProblem ranged_row = {2, 5,
      {-18, 5}, {3, -3}, {3, -3},
      {{14, 0}, {-2, 0}, {0, 0}, {0, 0}, {0, 1}},
      {'L', 'R', 'R', 'E', 'R'}, {43, -6, -1, 0, -3}, {0, 2, 4, 0, 5}};
   /* No nonzeros at all, and a binary column */
   const PrepProblem no_nonzeros = {2, 1,
      {1, -1}, {0, -2}, {1, 3}, {{0, 0}}, {'L'}, {1}, {0}};

   for (int i = 0; i < 2; i++){
      for (int cuts = 0; cuts < 2; cuts++){
	 OSIUNITTEST_ASSERT_ERROR(prepResultIs(crossed_bounds, levels[i], cuts,
					       false, 0.0), {}, "symphony",
				  "preprocessing: implied bounds cross");
	 OSIUNITTEST_ASSERT_ERROR(prepResultIs(violated_clique, levels[i],
					       cuts, false, 0.0), {},
				  "symphony",
				  "preprocessing: fixed binaries violate row");
	 OSIUNITTEST_ASSERT_ERROR(prepResultIs(redundant_row, levels[i], cuts,
					       true, -20.0), {}, "symphony",
				  "preprocessing: row becomes redundant");
	 OSIUNITTEST_ASSERT_ERROR(prepResultIs(ranged_row, levels[i], cuts,
					       false, 0.0), {}, "symphony",
				  "preprocessing: violated ranged row");
	 OSIUNITTEST_ASSERT_ERROR(prepResultIs(no_nonzeros, levels[i], cuts,
					       true, -3.0), {}, "symphony",
				  "preprocessing: no nonzeros");
      }
   }
}

/*===========================================================================*/
/* The row fixes all columns at 3, and the solve starts from that solution.
   Its value is summed up in another order than in preprocessing, which must
   not take the difference for a worse solution. */

static void testPreprocessingKnownSolution()
{
   int matbeg[4] = {0, 1, 2, 3}, matind[3] = {0, 0, 0};
   double matval[3] = {1.0, 1.0, 1.0}, obj[3] = {-0.7, -0.1, -0.1};
   double lb[3] = {0.0, 0.0, 0.0}, ub[3] = {3.0, 3.0, 3.0};
   double rhs[1] = {9.0}, x[3] = {3.0, 3.0, 3.0}, value = 0.0;
   char is_int[3] = {TRUE, TRUE, TRUE}, sense[1] = {'G'};

   for (int prep_level = 0; prep_level <= 5; prep_level += 5){
      sym_environment *env = sym_open_environment();
      sym_set_int_param(env, "verbosity", -10);
      sym_explicit_load_problem(env, 3, 1, matbeg, matind, matval, lb, ub,
				is_int, obj, NULL, sense, rhs, NULL, TRUE);
      sym_set_int_param(env, "prep_level", prep_level);
      sym_set_col_solution(env, x);
      sym_solve(env);
      bool ok = sym_get_status(env) == TM_OPTIMAL_SOLUTION_FOUND;
      if (ok){
	 sym_get_obj_val(env, &value);
	 ok = value > -2.7 - 1e-6 && value < -2.7 + 1e-6;
      }
      OSIUNITTEST_ASSERT_ERROR(ok, {}, "symphony",
			       "preprocessing: the known solution is optimal");
      sym_close_environment(env);
   }
}

/*===========================================================================*/

int main (int argc, const char *argv[])
{
#ifdef _OPENMP
   omp_set_dynamic(FALSE);
   omp_set_num_threads(1);
#endif

  std::string miplib3Dir;
  /*
    Start off with various bits of initialisation that don't really belong
    anywhere else.

    Synchronise C++ stream i/o with C stdio. This makes debugging
    output a bit more comprehensible. It still suffers from interleave of cout
    (stdout) and cerr (stderr), but -nobuf deals with that.
  */
  std::ios::sync_with_stdio() ;
  /*
    Suppress an popup window that Windows shows in response to a crash. See
    note at head of file.
  */
  WindowsErrorPopupBlocker();

  /*
    Process command line parameters.
  */
  std::map<std::string,std::string> parms;
  if (processParameters(argc,argv,parms) == false)
  { return 1; }

  std::string mpsDir = parms["-mpsDir"] ;
  std::string netlibDir = parms["-netlibDir"] ;
  miplib3Dir = parms["-miplib3Dir"];

#ifdef SYM_TEST_LP_INTERFACE
  testingMessage( "Now testing ranged rows in the LP interface\n\n" );
  OSIUNITTEST_CATCH_ERROR(testLpInterfaceRangedRows(), {}, "symphony",
			  "LP interface ranged rows");

  testingMessage( "Now testing copies of an empty problem description\n\n" );
  OSIUNITTEST_CATCH_ERROR(testCopyMipDescEmpty(), {}, "symphony",
			  "copy of an empty problem description");
#endif

#ifdef SYM_TEST_DUAL_RAYS
  testingMessage( "Now testing dual rays\n\n" );
  OSIUNITTEST_CATCH_ERROR(testDualRay(), {}, "symphony", "dual ray");
  OSIUNITTEST_CATCH_ERROR(testDualRaySmallInfeasibility(), {}, "symphony",
			  "dual ray, small infeasibility");
  OSIUNITTEST_CATCH_ERROR(testTreeRays(), {}, "symphony", "tree rays");

  testingMessage( "Now testing the dual function\n\n" );
  OSIUNITTEST_CATCH_ERROR(testDualFunctionClass(), {}, "symphony",
			  "DualFunction");
  OSIUNITTEST_CATCH_ERROR(testDualFunctionParameter(), {}, "symphony",
			  "dual function parameter");
  for (int exact = 0; exact < 2; exact++){
     OSIUNITTEST_CATCH_ERROR(testDualFunction(1, exact), {}, "symphony",
			     "dual function");
     OSIUNITTEST_CATCH_ERROR(testDualFunction(-1, exact), {}, "symphony",
			     "dual function of a maximization problem");
  }
  OSIUNITTEST_CATCH_ERROR(testDualFunctionPresolve(), {}, "symphony",
			  "dual function with preprocessing");
#endif
  testingMessage( "Now testing preprocessing\n\n" );
  OSIUNITTEST_CATCH_ERROR(testPreprocessing(), {}, "symphony",
			  "preprocessing");
  OSIUNITTEST_CATCH_ERROR(testPreprocessingKnownSolution(), {}, "symphony",
			  "preprocessing with a known solution");

  /*
    Test Osi{Row,Col}Cut routines.
   */
  {
    OsiSymSolverInterface symSi;
    symSi.setSymParam(OsiSymVerbosity, -1);
    testingMessage( "Now testing the OsiRowCut class with OsiSymSolverInterface\n\n");
    OSIUNITTEST_CATCH_ERROR(OsiRowCutUnitTest(&symSi,mpsDir), {}, "symphony", "rowcut unittest");
  }
  {
    OsiSymSolverInterface symSi;
    symSi.setSymParam(OsiSymVerbosity, -1);
    testingMessage( "Now testing the OsiColCut class with OsiSymSolverInterface\n\n" );
    OSIUNITTEST_CATCH_ERROR(OsiColCutUnitTest(&symSi,mpsDir), {}, "symphony", "colcut unittest");
  }
  {
    OsiSymSolverInterface symSi;
    symSi.setSymParam(OsiSymVerbosity, -1);
    testingMessage( "Now testing the OsiRowCutDebugger class with OsiSymSolverInterface\n\n" );
    OSIUNITTEST_CATCH_ERROR(OsiRowCutDebuggerUnitTest(&symSi,mpsDir), {}, "symphony", "rowcut debugger unittest");
  }

  /*
    Run the OsiSym class test. This will also call OsiSolverInterfaceCommonUnitTest.
   */
  testingMessage( "Now testing OsiSymSolverInterface\n\n" );
  OSIUNITTEST_CATCH_ERROR(OsiSymSolverInterfaceUnitTest(mpsDir,netlibDir), {}, "symphony", "Osi unittest");

  /*
    We have run the specialised unit test.
    Check now to see if we need to run through the Netlib problems.
   */
  if (parms.find("-testOsiSolverInterface") != parms.end())
  {
    // Create vector of solver interfaces
    OsiSymSolverInterface* symSi = new OsiSymSolverInterface();
    symSi->setSymParam(OsiSymVerbosity, -1);
    std::vector<OsiSolverInterface*> vecSi(1, symSi);

    testingMessage( "Testing OsiSolverInterface on Netlib problems.\n" );
    OSIUNITTEST_CATCH_ERROR(OsiSolverInterfaceMpsUnitTest(vecSi,netlibDir), {}, "symphony", "Netlib unittest");

    delete vecSi[0];
  }
  else
  {
    testingMessage( "***Skipped Testing of OsiSymSolverInterface on Netlib problems, use -testOsiSolverInterface to run them.***\n" );
  }

  if (miplib3Dir.length() > 0) {
    int test_status;
    int symargc;
    char* symargv[7];
    testingMessage( "Testing MIPLIB files\n" );

    sym_environment *env = sym_open_environment();
    /* assemble arguments for symphony: -T miplibdir, and -p 2 if we run the punittest */
    symargc = 5;
    symargv[0] = CoinStrdup(argv[0]);
    symargv[1] = "-T";
    symargv[2] = CoinStrdup(miplib3Dir.c_str());
    if( argv[0][0] == 'p' || argv[0][0] == 'P' ) {
       symargv[3] = "-p";
       symargv[4] = "2";
    }else{
       symargv[3] = "-p";
       symargv[4] = "0";
    }
    //sym_parse_command_line(env, symargc, const_cast<char**>(symargv));
    sym_set_int_param(env, "verbosity", -10);
    sym_test(env, symargc, symargv, &test_status);

    OSIUNITTEST_ASSERT_WARNING(test_status == 0, {}, "symphony", "testing MIPLIB");
  }

  /*
    We're done. Report on the results.
  */
  std::cout.flush();
  outcomes.print();

  int nerrors;
  int nerrors_expected;
  outcomes.getCountBySeverity(TestOutcome::ERROR, nerrors, nerrors_expected);

  if (nerrors > nerrors_expected)
    std::cerr << "Tests completed with " << nerrors - nerrors_expected << " unexpected errors." << std::endl ;
  else
    std::cerr << "All tests completed successfully\n";

  return nerrors - nerrors_expected;
}
