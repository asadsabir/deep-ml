import numpy as np

def jacobian_matrix(f, x: list[float], h: float = 1e-5) -> list[list[float]]:
	"""
	Compute the Jacobian matrix using numerical differentiation.
	
	Args:
		f: Function that takes a list and returns a list
		x: Point at which to evaluate the Jacobian
		h: Step size for finite differences
	
	Returns:
		Jacobian matrix as list of lists
	"""
	f_x = np.array(f(x))
	#derivative = f(x+h)-f(x)/h
	def partial_derivative(j):
		x_p_h = x
		#x_m_h = x
		x_p_h[j] += h
		#x_m_h[j] -= h

		#f_x_m_h = np.array(f(x_m_h))
		f_x_p_h = np.array(f(x_p_h))
		x[j] -= h
		return (f_x_p_h - f_x)/h
	
	output = []
	for j in range(len(x)):
		output.append(partial_derivative(j))
	
	output = np.array(output)
	output = np.transpose(output)
	return output


	
	# Your code here
	pass