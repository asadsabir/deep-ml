def average_growth(factors):
    # factors: one per year, e.g. [1.5, 0.5] is +50% then -50%
    # return one yearly factor that stands for all the years
    avg_factor = 1
    for f in factors:
        avg_factor *= f
    avg_factor = avg_factor ** (1/len(factors))
    return avg_factor
