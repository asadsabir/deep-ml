def chance_first_wins(score_first, score_second):
    # score_first, score_second: the reward model's scores for two answers
    # return the chance a person picks the first answer
    import numpy as np 
    diff = score_first - score_second
    prob = (np.tanh(diff/2) + 1)/2
    return prob
