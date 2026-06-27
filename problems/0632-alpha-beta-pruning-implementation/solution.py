def alpha_beta_pruning(tree, is_maximizing=True):
	"""
	Perform alpha-beta pruning on a game tree.

	Args:
		tree: A nested list representing the game tree. Leaf nodes are numbers,
		      internal nodes are lists of children.
		is_maximizing: Whether the root node is a maximizing player.

	Returns:
		A tuple (value, nodes_evaluated) where value is the optimal minimax
		value and nodes_evaluated is the number of leaf nodes examined.
	"""
	
	total_leaves = 0

	def compare_alpha(is_max,value,alpha=None):
		if not alpha:
			return False
		if is_max:
			return value >= alpha
		return value <= alpha
			

	def evaluate_node(node,local_is_max, alpha=None, total_leaves=0):
		if isinstance(node, float|int):
			total_leaves += 1
			return node, total_leaves
		
		beta, total_leaves = evaluate_node(node[0], not local_is_max, alpha=None,total_leaves = total_leaves)
		for child in node[1:]:
			if compare_alpha(local_is_max, beta, alpha):
				return beta, total_leaves

			child_value, total_leaves = evaluate_node(child, not local_is_max, alpha=beta,total_leaves=total_leaves)
			
			if local_is_max:
				beta = max(beta,child_value)
			else:
				beta = min(beta,child_value)
		return beta, total_leaves

	
	return evaluate_node(tree, is_maximizing)
	





	
			
		

			
			
			





			
				
				

	 
	pass