import numpy as np

def aggregate_episodic_info(infos: list) -> dict:
    """
    Aggregate episodic statistics from a list of step-level info dictionaries.
    
    Args:
        infos: List of info dictionaries from environment steps.
               Each dict may contain an 'episode' key with sub-dict
               having 'r' (total reward) and 'l' (length) keys.
    
    Returns:
        Dictionary with aggregated episode statistics.
    """
    summary = {
        "num_episodes":0,
        "mean_reward":0,
        "mean_length":0,
        "min_reward":np.inf,
        "max_reward":0,
        "min_length":np.inf,
        "max_length":0,
    }
    for info in infos:
        episode = info.get("episode",{})
        if episode:
            summary['num_episodes'] += 1
            
            reward = episode["r"]
            summary["mean_reward"] += reward
            if reward > summary["max_reward"]:
                summary["max_reward"] = reward
            if reward < summary["min_reward"]:
                summary["min_reward"] = reward

            length = episode["l"]
            summary["mean_length"] += length
            if length > summary["max_length"]:
                summary["max_length"] = length
            if length < summary["min_length"]:
                summary["min_length"] = length
    if not summary["num_episodes"]:
        summary["min_reward"] = 0
        summary["min_length"] = 0
        return summary
    summary["mean_reward"] = summary["mean_reward"]/summary["num_episodes"]
    summary["mean_length"] = summary["mean_length"]/summary["num_episodes"]
    return summary

    pass