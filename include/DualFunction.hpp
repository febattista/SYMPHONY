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

#ifndef DUAL_FUNCTION_HPP
#define DUAL_FUNCTION_HPP

#include <map>
#include <vector>

/*===========================================================================*\
 * A dual function of the problem
 *    min c^T x   s.t.   A x (<=, >=, =, ranged) b,  l <= x <= u,
 *                       some x_j integer,
 * from a branch and bound tree: a function of b that is never above the
 * optimal value. It consists of
 *  - duals and rays: vectors y of row multipliers, all different,
 *  - the tree: the bounds on the variables at each node.
 *
 * At a leaf with the bounds l^t <= x <= u^t,
 *    a dual y gives the bound   y^T b + min {(c - A^T y)^T x: l^t <= x <= u^t}
 *    a ray y proves that the leaf is infeasible if
 *                               y^T b + min {(-A^T y)^T x: l^t <= x <= u^t} > 0
 * and the value of the function is the smallest over the leaves of the
 * largest bound over all duals (infinity if a ray proves infeasibility).
 *
 * The bounds hold for any y whose signs fit the rows, whatever LP it is from.
 * So the signs are corrected here and the reduced costs computed here, and
 * the function stays valid when duals of several trees are mixed. A new tree
 * must be of the same problem, with any b.
 *
 * This class doesn't use SYMPHONY's data structures.
\*===========================================================================*/

class DualFunction {
public:
   /* The matrix is ordered by columns. The sense of a row is L, G, E, R
      (rhs - range <= row <= rhs) or N; ranges are only used for R. */
   DualFunction(int numCols, int numRows, const int *start, const int *index,
		const double *value, const double *cost, const double *lower,
		const double *upper, const char *isInteger, const char *sense,
		const double *range, double infinity);

   /* Whether the other function is of the same problem (for any b) */
   bool sameProblem(const DualFunction &other) const;

   /* Add a dual or a ray, unless the function has it already. Returns its
      number, or -1 if it can't be used (it isn't finite, or a ray is 0). */
   int addDual(const double *y) { return(add(duals, y, false)); }
   int addRay(const double *y) { return(add(rays, y, true)); }

   /* Set the tree: call beginTree(), add the nodes depth first, starting with
      the root (parent = -1, var = -1), and call endTree(). The other nodes get
      the bounds of their parent and lower <= x_var <= upper. The children of a
      node must contain all its integer points. dual and ray are the numbers
      of the dual and ray that the last solve found at the node, or -1.
      Returns the number of the node. A node with lower > upper is empty: it is
      infeasible for any b and needs no ray.
      A node that was in the tree before, with the same branchings from the
      root, keeps the duals and rays that were found there. */
   void beginTree();
   int addNode(int parent, int var, double lower, double upper,
	       int dual, int ray);
   void endTree();

   /* The value for the right hand side b: infinity if every leaf is
      infeasible, -infinity if there is no bound */
   double evaluate(const double *b) const;

   /* A bound for each node at the right hand side b, by the numbers that
      addNode() returned: the largest over the duals and rays that were found
      there and at the nodes above when they were leaves (see leafPieces());
      infinity if a ray proves infeasibility, -infinity if there are none. This
      is much faster than comparing all duals and rays as evaluate() does. */
   void leafBounds(const double *b, std::vector<double> &bounds) const;

   /* The function leaf by leaf, for example to model it in another problem. A
      leaf has pieces, each with a dual or ray y. For any right hand side b,
         dual:  y^T b + alpha is a lower bound for the leaf,
         ray:   the leaf is infeasible if y^T b + alpha > 0 (y is scaled to
                have the largest entry 1).
      The smallest over the leaves of the largest bound over their duals
      (infinity if a ray proves infeasibility) is a dual function too. Empty
      leaves are left out; if there are no others, the function is infinity. */
   struct Piece {
      bool isRay;
      int number;
      double alpha;
   };

   /* The pieces of a leaf (0, ..., numLeaves() - 1): the duals and rays found
      there, and at the nodes above when they were leaves in an earlier solve;
      those of the leaf come first, and for each node the newest. If that has
      no dual, the one of the closest node above is added, if there is any.
      These are few of the pieces that evaluate() can use, but as long as the
      tree only grows they are enough for the optimal value at all right hand
      sides solved so far. The values aren't rounded up to a possible optimal
      value as in evaluate(). So where leaves were pruned for having a bound
      within the granularity of the best solution, they are lower by that. */
   int numLeaves() const { return(static_cast<int>(leaves.size())); }
   void leafPieces(int leaf, std::vector<Piece> &result) const;

   /* Get the dual or ray y with this number (numRows() entries) */
   void multipliers(bool isRay, int number, double *y) const;

   int numRows() const { return(m); }
   int numDuals() const { return(duals.size()); }
   int numRays() const { return(rays.size()); }

private:
   /* A bound's part that depends on the variables: the sum of the finite
      terms, and the number of terms that are -infinity */
   struct VarPart {
      double value;
      int numInf;
   };

   struct Entry {
      int index;
      double value;
   };

   /* Vectors of row multipliers, all different */
   struct Multipliers {
      std::vector<int> start;                   /* the nonzeros by vector */
      std::vector<Entry> entries;
      std::vector<std::vector<Entry> > redCost; /* the reduced costs (-A^T y
						   for rays) by variable */
      std::vector<VarPart> root;                /* at the root's bounds */
      std::multimap<double, int> byKey;         /* see find() */

      Multipliers(): start(1, 0) {}

      int size() const { return(static_cast<int>(root.size())); }
   };

   /* A dual or ray that was found at a node, by the last solve or before */
   struct NodePiece {
      bool isRay;
      bool atLeaf;                     /* the node was a leaf then */
      int number;
      VarPart part;                    /* at the node */
   };

   struct Node {
      int parent, end;                 /* end: the node after its subtree */
      int depth;
      int var;
      double lower, upper;             /* bounds of var here ... */
      double parentLower, parentUpper; /* ... and at the parent */
      int firstPiece, endPiece;        /* its pieces, the newest first */
      int numNew;                      /* those found by the last solve */
      bool empty;                      /* no x has the node's bounds */
      int old;                         /* number in the tree before, or -1 */
      bool matched;                    /* it is old of a node of the new tree */
   };

   int add(Multipliers &set, const double *y, bool isRay);
   int find(const Multipliers &set, const std::vector<Entry> &y,
	    double key) const;
   int findOld(const Node &node);
   void branch(const Node &node, double redCost, VarPart &part) const;
   VarPart varPart(const Multipliers &set, int number, int node) const;
   void rowParts(const double *b, std::vector<double> &dualValue,
		 std::vector<double> &rayValue) const;
   void branchAll(const Multipliers &set, const std::vector<int> &path,
		  int depth, std::vector<std::vector<VarPart> > &parts) const;
   double largestBound(const std::vector<VarPart> &dualParts,
		       const std::vector<VarPart> &rayParts,
		       const std::vector<double> &dualValue,
		       const std::vector<double> &rayValue,
		       double enough) const;
   double roundUp(double bound) const;

   int n, m;
   std::vector<int> start, index;
   std::vector<double> value, cost, lower, upper, range;
   std::vector<char> isInteger, sense;
   double infinity;
   double granularity;          /* the optimal value is a multiple, or 0 */
   std::vector<double> weight;  /* of the rows, see find() */

   Multipliers duals, rays;
   std::vector<Node> nodes, oldNodes;            /* depth first */
   std::vector<NodePiece> pieces, oldPieces;     /* by node */
   std::vector<int> leaves;
};

#endif
