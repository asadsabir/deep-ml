import numpy as np

def kinematic_vehicle_model(initial_state: np.ndarray, controls: np.ndarray, wheelbase: float, dt: float) -> np.ndarray:
    """
    Simulate vehicle motion using the kinematic bicycle model.
    
    Args:
        initial_state: numpy array of shape (4,) with [x, y, theta, v]
        controls: numpy array of shape (N, 2) with [acceleration, steering_angle] per step
        wheelbase: distance between front and rear axles in meters
        dt: time step in seconds
    
    Returns:
        numpy array of shape (N+1, 4) with [x, y, theta, v] at each time step
    """
    # x, y, theta, v
    def get_v_components(state,steering_angle):
        v = state[3]
        theta = state[2]
        #v_h = v * np.cos(steering_angle)
        return np.array([v*np.tan(steering_angle), v * np.cos(theta), v * np.sin(theta)])

    def update_state(state,control):
        current_v = get_v_components(state,control[1])
        x = state[0] + current_v[1]*dt
        y = state[1] + current_v[2]*dt
        theta = state[2] + (current_v[0]*dt/wheelbase)
        v = state[3] + control[0]*dt
        return [ x, y, theta, v]
    num_steps, _ = controls.shape
    future_states = [initial_state.tolist()]

    for step in range(num_steps):
        future_states.append(update_state(future_states[-1],controls[step]))

    
    return future_states
        
    pass