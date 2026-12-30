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
 * The dual function: a lower bound on the optimal value for every right hand
 * side, from the branch and bound trees of the solves so far. The example is
 *
 *    phi(zeta) = min  3x1 +  5x2        + 7x4 + 10x5 + 2x6 + 10x7
 *                s.t.  x1 + 10x2 - 10x3 + 8x4 -   x5 + 7x6 -  6x7 >= zeta
 *                     -x1 +  4x2 +  9x3 + 3x4 +  2x5 + 6x6 - 10x7  = 4
 *                          -  5x2       -  x4                     >= -5
 *                          -  5x2                          -  x7  >= -5
 *                     x1, x2 binary, x3, ..., x7 >= 0
 *
 * It is solved for a few values of zeta. After each solve the dual function is
 * updated: it equals phi at all values of zeta solved so far (marked with *)
 * and is a lower bound on phi everywhere else.
\*===========================================================================*/

#include <cstdio>

#include "symphony.h"

#define NUM_COLS 7
#define NUM_ROWS 4
#define NUM_SOLVES 3
#define NUM_POINTS 13

static void print_value(double value, char mark)
{
   if (value >= sym_get_infinity()){
      printf("%10s%c", "infeasible", mark);
   }else{
      printf("%10.3f%c", value, mark);
   }
}

int main(int argc, char **argv)
{
   double infinity = sym_get_infinity();

   /* The matrix by columns */
   int start[NUM_COLS+1] = {0, 2, 6, 8, 11, 13, 15, 18};
   int index[18] = {0, 1,  0, 1, 2, 3,  0, 1,  0, 1, 2,  0, 1,  0, 1,  0, 1, 3};
   double value[18] = {1, -1,  10, 4, -5, -5,  -10, 9,  8, 3, -1,  -1, 2,
		       7, 6,  -6, -10, -1};
   double obj[NUM_COLS] = {3, 5, 0, 7, 10, 2, 10};
   double lb[NUM_COLS] = {0, 0, 0, 0, 0, 0, 0};
   double ub[NUM_COLS] = {1, 1, infinity, infinity, infinity, infinity,
			  infinity};
   char is_int[NUM_COLS] = {TRUE, TRUE, FALSE, FALSE, FALSE, FALSE, FALSE};
   char sense[NUM_ROWS] = {'G', 'E', 'G', 'G'};
   double rhs[NUM_ROWS] = {0, 4, -5, -5};

   /* The values of zeta to solve for, and those to print the bound for */
   double solved[NUM_SOLVES] = {5, 50, 15};
   double bound[NUM_SOLVES][NUM_POINTS], phi[NUM_POINTS];
   int i, k, s;

   sym_environment *env = sym_open_environment();
   sym_set_int_param(env, "verbosity", -2);
   sym_explicit_load_problem(env, NUM_COLS, NUM_ROWS, start, index, value, lb,
			     ub, is_int, obj, NULL, sense, rhs, NULL, TRUE);

   /* This must be set before the first solve. It keeps the trees, and turns
      off cuts and all else that would make the dual function weaker. */
   sym_set_int_param(env, "keep_dual_function_description", TRUE);

   for (k = 0; k < NUM_SOLVES; k++){
      sym_set_row_lower(env, 0, solved[k]);
      if (k == 0){
	 sym_solve(env);
      }else{
	 sym_warm_solve(env); /* continues with the tree of the last solve */
      }

      /* Create the dual function, or add what the last solve has found */
      sym_build_dual_func(env);

      for (i = 0; i < NUM_POINTS; i++){
	 rhs[0] = 5*i;
	 sym_evaluate_dual_function(env, rhs, NUM_ROWS, &bound[k][i]);
      }
   }
   sym_close_environment(env);

   /* The optimal values, to compare */
   env = sym_open_environment();
   sym_set_int_param(env, "verbosity", -2);
   rhs[0] = 0;
   sym_explicit_load_problem(env, NUM_COLS, NUM_ROWS, start, index, value, lb,
			     ub, is_int, obj, NULL, sense, rhs, NULL, TRUE);
   for (i = 0; i < NUM_POINTS; i++){
      sym_set_row_lower(env, 0, 5*i);
      sym_solve(env);
      if (sym_is_proven_primal_infeasible(env)){
	 phi[i] = infinity;
      }else{
	 sym_get_obj_val(env, &phi[i]);
      }
   }

   printf("\nThe dual function after each solve, and the optimal value phi\n\n");
   printf("  zeta");
   for (k = 0; k < NUM_SOLVES; k++){
      printf("   zeta=%2g ", solved[k]);
   }
   printf("        phi\n");
   for (i = 0; i < NUM_POINTS; i++){
      printf("%6d", 5*i);
      for (k = 0; k < NUM_SOLVES; k++){
	 char mark = ' ';
	 for (s = 0; s <= k; s++){
	    if (solved[s] == 5*i){
	       mark = '*';
	    }
	 }
	 print_value(bound[k][i], mark);
      }
      print_value(phi[i], ' ');
      printf("\n");
   }

   sym_close_environment(env);

   return(0);
}
