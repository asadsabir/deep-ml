def pass_at_k(tries, correct, k):
    # tries: how many answers the model wrote
    # correct: how many of them are right
    # k: how many different answers you pick at random
    # return the chance at least one of your k is right
    chance_all_wrong = 1
    for _ in range(k):
        chance_all_wrong = chance_all_wrong * ((tries - correct)/tries)
        tries -= 1

    return 1 - chance_all_wrong
