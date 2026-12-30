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

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "DualFunction.hpp"

/* Vectors closer than this (relative to their size) are the same */
static const double SAME_TOL = 1e-9;
/* A ray proves infeasibility if its value is above this (relative to the
   size of the terms) */
static const double RAY_TOL = 1e-9;
/* A reduced cost that points to an infinite bound counts as 0 up to this
   (relative to the largest term in it), as in the LP solver. For a ray it
   must be smaller, since the value is only compared to 0. */
static const double DUAL_INF_TOL = 1e-7;
static const double RAY_INF_TOL = 1e-9;
/* Rounding errors in a sum, relative to its largest term */
static const double ZERO_TOL = 1e-13;
/* Tolerances for rounding the value up to a multiple of the granularity:
   absolute, and relative to the value */
static const double ROUND_TOL = 1e-7;
static const double ROUND_REL_TOL = 1e-10;
/* Ranges closer than this are the same. They are differences of row bounds, so
   changing both bounds by the same amount can change the last digits. */
static const double RANGE_TOL = 1e-7;

static const double INF = std::numeric_limits<double>::infinity();

/*===========================================================================*/

DualFunction::DualFunction(int numCols, int numRows, const int *start,
			   const int *index, const double *value,
			   const double *cost, const double *lower,
			   const double *upper, const char *isInteger,
			   const char *sense, const double *range,
			   double infinity):
   n(numCols), m(numRows),
   start(start, start + n + 1), index(index, index + start[n]),
   value(value, value + start[n]), cost(cost, cost + n),
   lower(lower, lower + n), upper(upper, upper + n), range(m, 0.0),
   isInteger(isInteger, isInteger + n), sense(sense, sense + m),
   infinity(infinity), granularity(0.0), weight(m)
{
   std::mt19937 random;

   for (int i = 0; i < m; i++){
      if (sense[i] == 'R'){
	 this->range[i] = range[i];
      }
      weight[i] = 1.0 + random()/4294967296.0;
   }

   /* If all costs are integer and only integer variables have one, the
      optimal value is a multiple of their greatest common divisor */
   for (int j = 0; j < n; j++){
      double a = std::fabs(cost[j]), b = granularity;
      if (a == 0.0){
	 continue;
      }
      if (!isInteger[j] || a != std::floor(a) || a > 1e9){
	 granularity = 0.0;
	 break;
      }
      while (b > 0.0){
	 double r = std::fmod(a, b);
	 a = b;
	 b = r;
      }
      granularity = a;
   }
}

/*===========================================================================*/

bool DualFunction::sameProblem(const DualFunction &other) const
{
   if (n != other.n || m != other.m || start != other.start ||
       index != other.index || value != other.value || cost != other.cost ||
       lower != other.lower || upper != other.upper ||
       isInteger != other.isInteger || sense != other.sense){
      return(false);
   }
   for (int i = 0; i < m; i++){
      if (std::fabs(range[i] - other.range[i]) > RANGE_TOL &&
	  (range[i] < infinity || other.range[i] < infinity)){
	 return(false);
      }
   }
   return(true);
}

/*===========================================================================*\
 * The number of a vector of the set that is the same as y, up to rounding
 * errors, or -1.
 *
 * Two vectors are the same if the 1-norm of their difference is at most
 * SAME_TOL times that of y. Rounding the entries and comparing the results
 * (or a hash of them) isn't enough: equal vectors differ after rounding if
 * an entry is close to where the rounding jumps. The key of a vector is its
 * product with fixed random weights in [1, 2). The keys of two vectors differ
 * at most by twice the 1-norm of their difference. So all vectors that are
 * the same as y are in a small interval of the ordered keys, and few others
 * are, and those are compared entry by entry.
\*===========================================================================*/

int DualFunction::find(const Multipliers &set, const std::vector<Entry> &y,
		       double key) const
{
   double tol = 0.0;
   std::multimap<double, int>::const_iterator it;

   for (size_t k = 0; k < y.size(); k++){
      tol += SAME_TOL*std::fabs(y[k].value);
   }
   for (it = set.byKey.lower_bound(key - 2.0*tol);
	it != set.byKey.end() && it->first <= key + 2.0*tol; ++it){
      const Entry *z = set.entries.data() + set.start[it->second];
      const Entry *zEnd = set.entries.data() + set.start[it->second + 1];
      double diff = 0.0;
      for (size_t k = 0; k < y.size() || z < zEnd;){
	 if (z == zEnd || (k < y.size() && y[k].index < z->index)){
	    diff += std::fabs(y[k++].value);
	 }else if (k == y.size() || z->index < y[k].index){
	    diff += std::fabs((z++)->value);
	 }else{
	    diff += std::fabs(y[k++].value - (z++)->value);
	 }
      }
      if (diff <= tol){
	 return(it->second);
      }
   }
   return(-1);
}

/*===========================================================================*/

int DualFunction::add(Multipliers &set, const double *y, bool isRay)
{
   std::vector<double> multiplier(m, 0.0);
   std::vector<Entry> entries;
   VarPart root = {0.0, 0};
   double largest = 0.0, key = 0.0;
   int number;

   for (int i = 0; i < m; i++){
      if (!std::isfinite(y[i])){
	 return(-1);
      }
      largest = std::max(largest, std::fabs(y[i]));
   }

   /* Rays are scaled, so that the multiples of a ray are the same. A
      multiplier that points to an infinite bound of its row is set to 0. */
   for (int i = 0; i < m; i++){
      if (std::fabs(y[i]) <= ZERO_TOL*largest || sense[i] == 'N' ||
	  (sense[i] == 'L' && y[i] > 0.0) || (sense[i] == 'G' && y[i] < 0.0) ||
	  (sense[i] == 'R' && y[i] > 0.0 && range[i] >= infinity)){
	 continue;
      }
      Entry entry = {i, isRay ? y[i]/largest : y[i]};
      entries.push_back(entry);
      multiplier[i] = entry.value;
      key += weight[i]*entry.value;
      if (sense[i] == 'R' && entry.value > 0.0){
	 root.value -= range[i]*entry.value; /* the row's lower bound is used */
      }
   }
   if (isRay && entries.empty()){
      return(-1);
   }
   if ((number = find(set, entries, key)) >= 0){
      return(number);
   }

   number = set.size();
   set.redCost.resize(n);
   for (int j = 0; j < n; j++){
      double d = isRay ? 0.0 : cost[j];
      largest = std::fabs(d);
      for (int k = start[j]; k < start[j+1]; k++){
	 double term = value[k]*multiplier[index[k]];
	 d -= term;
	 largest = std::max(largest, std::fabs(term));
      }
      double bound = d > 0.0 ? lower[j] : upper[j];
      bool isInf = std::fabs(bound) >= infinity;
      double tol = !isInf ? ZERO_TOL*largest :
	 isRay ? RAY_INF_TOL*largest : DUAL_INF_TOL*std::max(1.0, largest);
      if (std::fabs(d) <= tol){
	 continue;
      }
      Entry entry = {number, d};
      set.redCost[j].push_back(entry);
      if (isInf){
	 root.numInf++;
      }else{
	 root.value += d*bound;
      }
   }
   set.entries.insert(set.entries.end(), entries.begin(), entries.end());
   set.start.push_back(static_cast<int>(set.entries.size()));
   set.root.push_back(root);
   set.byKey.insert(std::make_pair(key, number));
   return(number);
}

/*===========================================================================*\
 * Change a bound's variable part from the bounds at the parent of a node to
 * the bounds at the node, for the reduced cost of the branching variable
\*===========================================================================*/

inline void DualFunction::branch(const Node &node, double redCost,
				 VarPart &part) const
{
   double from = redCost > 0.0 ? node.parentLower : node.parentUpper;
   double to = redCost > 0.0 ? node.lower : node.upper;

   if (from == to){
      return;
   }
   if (std::fabs(from) >= infinity){
      part.numInf--;
      part.value += redCost*to;
   }else{
      part.value += redCost*(to - from);
   }
}

/*===========================================================================*/

DualFunction::VarPart DualFunction::varPart(const Multipliers &set, int number,
					    int node) const
{
   VarPart part = set.root[number];

   for (int k = node; nodes[k].var >= 0; k = nodes[k].parent){
      const std::vector<Entry> &redCost = set.redCost[nodes[k].var];
      std::vector<Entry>::const_iterator it =
	 std::lower_bound(redCost.begin(), redCost.end(), number,
			  [](const Entry &entry, int i)
			  { return(entry.index < i); });
      if (it != redCost.end() && it->index == number){
	 branch(nodes[k], it->value, part);
      }
   }
   return(part);
}

/*===========================================================================*/

void DualFunction::beginTree()
{
   oldNodes.swap(nodes);
   oldPieces.swap(pieces);
   nodes.clear();
   pieces.clear();
   leaves.clear();
}

/*===========================================================================*/

int DualFunction::addNode(int parent, int var, double lower, double upper,
			  int dual, int ray)
{
   const int number = static_cast<int>(nodes.size());
   const int first = static_cast<int>(pieces.size());
   Node node = {parent, 0, 0, var, 0.0, 0.0, 0.0, 0.0, first, first, 0, false,
		-1, false};

   if (var >= 0){
      node.depth = nodes[parent].depth + 1;
      node.parentLower = this->lower[var];
      node.parentUpper = this->upper[var];
      for (int k = parent; k >= 0; k = nodes[k].parent){
	 if (nodes[k].var == var){
	    node.parentLower = nodes[k].lower;
	    node.parentUpper = nodes[k].upper;
	    break;
	 }
      }
      node.lower = std::max(lower, node.parentLower);
      node.upper = std::min(upper, node.parentUpper);
      node.empty = nodes[parent].empty || node.lower > node.upper;
   }
   node.old = findOld(node);
   nodes.push_back(node);
   for (int k = number; k >= 0; k = nodes[k].parent){
      nodes[k].end = number + 1;
   }

   /* The pieces of the last solve, then the others that the node had before.
      Those have the same variable parts as before, since the bounds are the
      same. */
   if (dual >= 0){
      NodePiece piece = {false, false, dual, varPart(duals, dual, number)};
      pieces.push_back(piece);
   }
   if (ray >= 0){
      NodePiece piece = {true, false, ray, varPart(rays, ray, number)};
      pieces.push_back(piece);
   }
   const int endNew = static_cast<int>(pieces.size());
   if (node.old >= 0){
      const Node &old = oldNodes[node.old];
      for (int p = old.firstPiece; p < old.endPiece; p++){
	 const NodePiece &piece = oldPieces[p];
	 int q = first;
	 while (q < endNew && (pieces[q].isRay != piece.isRay ||
			       pieces[q].number != piece.number)){
	    q++;
	 }
	 if (q == endNew){
	    pieces.push_back(piece);
	 }else if (piece.atLeaf){
	    pieces[q].atLeaf = true;
	 }
      }
   }
   nodes[number].numNew = endNew - first;
   nodes[number].endPiece = static_cast<int>(pieces.size());
   return(number);
}

/*===========================================================================*\
 * The node of the tree before with the same branchings from the root, or -1.
 * Two children can have the same bounds, for example if the variable was fixed
 * after the branching, so a node is found only once.
\*===========================================================================*/

int DualFunction::findOld(const Node &node)
{
   if (node.parent < 0){
      return(oldNodes.empty() ? -1 : 0);
   }
   const int parent = nodes[node.parent].old;
   if (parent >= 0){
      for (int k = parent + 1; k < oldNodes[parent].end; k = oldNodes[k].end){
	 if (!oldNodes[k].matched && oldNodes[k].var == node.var &&
	     oldNodes[k].lower == node.lower &&
	     oldNodes[k].upper == node.upper){
	    oldNodes[k].matched = true;
	    return(k);
	 }
      }
   }
   return(-1);
}

/*===========================================================================*\
 * Now it is known which nodes are leaves
\*===========================================================================*/

void DualFunction::endTree()
{
   for (int k = 0; k < static_cast<int>(nodes.size()); k++){
      if (nodes[k].end == k + 1 && !nodes[k].empty){
	 leaves.push_back(k);
	 for (int p = 0; p < nodes[k].numNew; p++){
	    pieces[nodes[k].firstPiece + p].atLeaf = true;
	 }
      }
   }
   std::vector<Node>().swap(oldNodes);
   std::vector<NodePiece>().swap(oldPieces);
}

/*===========================================================================*\
 * Collect the pieces from the leaf up to the root: those found when the node
 * was a leaf, and if there is no dual among them, the first other one
\*===========================================================================*/

void DualFunction::leafPieces(int leaf, std::vector<Piece> &result) const
{
   bool hasDual = false;

   result.clear();
   for (int pass = 0; pass < 2 && !hasDual; pass++){
      for (int k = leaves[leaf]; k >= 0; k = nodes[k].parent){
	 for (int p = nodes[k].firstPiece; p < nodes[k].endPiece; p++){
	    const NodePiece &piece = pieces[p];
	    bool use = pass == 0 ? piece.atLeaf : !piece.isRay && !hasDual;
	    for (size_t q = 0; q < result.size() && use; q++){
	       use = result[q].isRay != piece.isRay ||
		  result[q].number != piece.number;
	    }
	    if (!use){
	       continue;
	    }
	    VarPart part = varPart(piece.isRay ? rays : duals, piece.number,
				   leaves[leaf]);
	    if (part.numInf == 0){
	       Piece atThisLeaf = {piece.isRay, piece.number, part.value};
	       result.push_back(atThisLeaf);
	       hasDual = hasDual || !piece.isRay;
	    }
	 }
      }
   }
}

/*===========================================================================*/

void DualFunction::multipliers(bool isRay, int number, double *y) const
{
   const Multipliers &set = isRay ? rays : duals;

   std::fill(y, y + m, 0.0);
   for (int k = set.start[number]; k < set.start[number+1]; k++){
      y[set.entries[k].index] = set.entries[k].value;
   }
}

/*===========================================================================*/

double DualFunction::roundUp(double bound) const
{
   if (granularity == 0.0 || !std::isfinite(bound)){
      return(bound);
   }
   double tol = std::max(ROUND_TOL, ROUND_REL_TOL*std::fabs(bound));
   return(std::ceil((bound - tol)/granularity)*granularity);
}

/*===========================================================================*\
 * Compute the variable parts of all vectors at a node from those at its
 * parent. path has the nodes from the root to the node, parts the variable
 * parts at each of them.
\*===========================================================================*/

void DualFunction::branchAll(const Multipliers &set,
			     const std::vector<int> &path, int depth,
			     std::vector<std::vector<VarPart> > &parts) const
{
   parts.resize(std::max(parts.size(), static_cast<size_t>(depth + 1)));
   if (depth == 0){
      parts[0] = set.root;
      return;
   }
   parts[depth] = parts[depth-1];
   if (set.size() > 0){
      const Node &node = nodes[path[depth]];
      const std::vector<Entry> &redCost = set.redCost[node.var];
      for (size_t k = 0; k < redCost.size(); k++){
	 branch(node, redCost[k].value, parts[depth][redCost[k].index]);
      }
   }
}

/*===========================================================================*\
 * The largest bound at a node over all duals and rays, from their variable
 * parts there and their terms y^T b. The search stops at the first bound that
 * isn't below enough.
\*===========================================================================*/

double DualFunction::largestBound(const std::vector<VarPart> &dualParts,
				  const std::vector<VarPart> &rayParts,
				  const std::vector<double> &dualValue,
				  const std::vector<double> &rayValue,
				  double enough) const
{
   double bound = -INF;

   for (int p = 0; p < rays.size(); p++){
      if (rayParts[p].numInf == 0 && rayValue[p] + rayParts[p].value > 0.0){
	 return(INF);
      }
   }
   for (int p = 0; p < duals.size(); p++){
      if (dualParts[p].numInf == 0 &&
	  dualValue[p] + dualParts[p].value > bound){
	 bound = dualValue[p] + dualParts[p].value;
	 if (roundUp(bound) >= enough){
	    break;
	 }
      }
   }
   return(roundUp(bound));
}

/*===========================================================================*\
 * The terms y^T b of all duals and rays (for the rays, minus the tolerance)
\*===========================================================================*/

void DualFunction::rowParts(const double *b, std::vector<double> &dualValue,
			    std::vector<double> &rayValue) const
{
   dualValue.assign(duals.size(), 0.0);
   rayValue.assign(rays.size(), 0.0);
   for (int p = 0; p < duals.size(); p++){
      for (int k = duals.start[p]; k < duals.start[p+1]; k++){
	 dualValue[p] += duals.entries[k].value*b[duals.entries[k].index];
      }
   }
   for (int p = 0; p < rays.size(); p++){
      double scale = 1.0;
      for (int k = rays.start[p]; k < rays.start[p+1]; k++){
	 double term = rays.entries[k].value*b[rays.entries[k].index];
	 rayValue[p] += term;
	 scale += std::fabs(term);
      }
      rayValue[p] -= RAY_TOL*scale;
   }
}

/*===========================================================================*\
 * The smallest bound over the leaves, where the bound of a leaf is the
 * largest over all duals and rays.
 *
 * A node can be skipped with its subtree if a single dual or ray gives a
 * bound that isn't below the smallest one so far. Those found at the node
 * usually do. Only for a leaf where they don't, all the others are tried:
 * their variable parts are computed along the path from the root, as far as
 * it differs from that of the last such leaf, until they give a bound that is
 * good enough at a node of the path.
\*===========================================================================*/

double DualFunction::evaluate(const double *b) const
{
   const int numNodes = static_cast<int>(nodes.size());
   std::vector<double> dualValue, rayValue;
   std::vector<std::vector<VarPart> > dualParts, rayParts; /* by depth */
   std::vector<int> path;
   double smallest = INF;
   int known = -1; /* the parts are known down to this depth of the path */

   if (numNodes == 0){
      return(-INF);
   }

   rowParts(b, dualValue, rayValue);

   for (int k = 0; k < numNodes;){
      const Node &node = nodes[k];
      double bound = -INF;

      if (node.empty){
	 k = node.end;
	 continue;
      }
      known = std::min(known, node.depth - 1);
      path.resize(node.depth);
      path.push_back(k);

      for (int p = node.firstPiece; p < node.endPiece && bound < smallest;
	   p++){
	 const NodePiece &piece = pieces[p];
	 if (piece.part.numInf > 0){
	    continue;
	 }
	 if (!piece.isRay){
	    bound = std::max(bound, roundUp(dualValue[piece.number] +
					    piece.part.value));
	 }else if (rayValue[piece.number] + piece.part.value > 0.0){
	    bound = INF;
	 }
      }
      if (bound >= smallest){
	 k = node.end;
	 continue;
      }
      if (node.end > k + 1){
	 k++; /* go to the first child */
	 continue;
      }

      do{
	 known++;
	 branchAll(rays, path, known, rayParts);
	 branchAll(duals, path, known, dualParts);
	 bound = largestBound(dualParts[known], rayParts[known], dualValue,
			      rayValue, smallest);
      }while (bound < smallest && known < node.depth);

      smallest = std::min(smallest, bound);
      k = nodes[path[known]].end;
   }
   return(smallest);
}

/*===========================================================================*\
 * Only the duals and rays that leafPieces() has for a leaf are used. Otherwise,
 * if a warm solve prunes a leaf by another one, these pieces would no longer
 * give the optimal value.
\*===========================================================================*/

void DualFunction::leafBounds(const double *b,
			      std::vector<double> &bounds) const
{
   std::vector<double> dualValue, rayValue;

   rowParts(b, dualValue, rayValue);
   bounds.resize(nodes.size());
   for (size_t k = 0; k < nodes.size(); k++){
      const Node &node = nodes[k];
      double bound = node.empty ? INF :
	 node.parent >= 0 ? bounds[node.parent] : -INF;

      for (int p = node.firstPiece; p < node.endPiece && bound < INF; p++){
	 const NodePiece &piece = pieces[p];
	 if (!piece.atLeaf || piece.part.numInf > 0){
	    continue;
	 }
	 if (!piece.isRay){
	    bound = std::max(bound, dualValue[piece.number] + piece.part.value);
	 }else if (rayValue[piece.number] + piece.part.value > 0.0){
	    bound = INF;
	 }
      }
      bounds[k] = bound;
   }
}
