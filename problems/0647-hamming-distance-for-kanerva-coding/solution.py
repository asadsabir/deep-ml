import numpy as np

def hamming_distance_kanerva(state: list, prototypes: list, threshold: int) -> tuple:
	"""
	Compute Hamming distances and find active prototypes for Kanerva coding.

	Args:
		state: Binary state vector (list of 0s and 1s).
		prototypes: List of binary prototype vectors.
		threshold: Maximum Hamming distance for a prototype to be active.

	Returns:
		Tuple of (distances, active_indices).
	"""
	output = ([],[])
	for i, prototype in enumerate(prototypes):
		distance = 0
		for s,p in zip(state,prototype):
			if s != p:
				distance += 1
		output[0].append(distance)
		if threshold >= distance:
			output[1].append(i)
	return output 
	pass