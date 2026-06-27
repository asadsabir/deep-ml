def distributed_stats(nodes, lo, hi):
    # nodes: list of lists of integers, each integer in [lo, hi]
    # return a tuple (mode, median): mode is int, median is float
    total = 0
    frqs = [0] * (hi-lo+1)
    for node in nodes:
        for num in node:
            frqs[num-lo] += 1
            total += 1

    if total % 2 == 1:
        median_cum_freq = [(total+1)/2, (total+1)/2]
    else:
        median_cum_freq = [int(total/2), int(total/2 + 1)]

    counter = 0
    median = 0
    mode_value = 0
    mode = lo
    for i,frq in enumerate(frqs):
        counter += frq

        if frq > mode_value:
            mode = i + lo
            mode_value = frq
        if counter >= median_cum_freq[0]:
            median += (i+lo)/2
            median_cum_freq[0] = total+1
                
        if counter >= median_cum_freq[1]:
            median += (i+lo)/2
            median_cum_freq[1] = total+1
    return mode, median
    pass