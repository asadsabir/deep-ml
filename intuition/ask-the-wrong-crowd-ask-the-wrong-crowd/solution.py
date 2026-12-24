def estimate(ratings, asked_chances, wanted_chances):
    # ratings[i]: what the i-th person you asked said (1 to 10)
    # asked_chances[i]: how common their kind is in the crowd you asked
    # wanted_chances[i]: how common their kind is in the crowd you want
    # return the average rating you'd expect in the crowd you want
    weighted_ratings = []
    for rating, asked, wanted in zip(ratings, asked_chances, wanted_chances):
        weighted_ratings.append((rating / asked)*wanted)
    return sum(weighted_ratings)/len(weighted_ratings)

