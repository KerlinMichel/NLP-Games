import itertools
import json
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

from text_embedding import embed_text


def is_candidate_group_one_away(candidate_group, word_group_idx):
    group_index_count = defaultdict(int)
    for word in candidate_group:
        group_index = word_group_idx[word]
        group_index_count[group_index] += 1
    
    group_index_counts = list(group_index_count.values())
    # candidate group is one away if all words map to 2 groups and one of the groups has a count of 1
    return len(group_index_counts) == 2 and (group_index_counts[0] == 1 or group_index_counts[1] == 1)

def candidate_groups_almost_match(candidate_group_1: list[str], candidate_group_2: list[str]):
    """
    Returns true if two candidate groups of size n share n-1 words
    """
    if len(candidate_group_1) != len(candidate_group_2):
        print(candidate_group_1)
        print(candidate_group_2)
        raise ValueError("candidate_group and one_away_candidate_group must be the same length")

    return len(list(set(candidate_group_1 + candidate_group_2))) == (len(candidate_group_1) + 1)

def is_candidate_group_a_correct_guess(candidate_group: list[str], word_group_index: dict[str, int]):
    """
    Returns true if all the words in a candidate group map to the same group id from the word_group_index map
    """
    return len(set(word_group_index[word] for word in candidate_group)) == 1

def any_matching_words_in_word_groups(word_group_1: list[str], word_group_2: list[str]):
    return any(word in word_group_2 for word in word_group_1)

def solve_connections(word_group_idx: dict[str, int], max_number_wrong_guesses: int=4):
    words = list(word_group_idx.keys())

    word_to_text_embedding = {word: embed_text(word) for word in words}

    num_groups = len(set(word_group_idx.values()))

    candidate_groups = list(itertools.combinations(words, num_groups))

    candidate_group_to_mean_vector = {}
    candidate_group_cosine_spread_to_mean = {}
    for group in candidate_groups:
        text_embeddings = [word_to_text_embedding[word] for word in group]

        group_mean_text_embedding = torch.mean(torch.stack(text_embeddings), dim=0)

        candidate_group_to_mean_vector[group] = group_mean_text_embedding

        cosine_sim_sum = sum(
            [
                F.cosine_similarity(embedding, group_mean_text_embedding, dim=-1)
                for embedding in text_embeddings
            ]
        )

        candidate_group_cosine_spread_to_mean[group] = 1. / cosine_sim_sum

    sorted_candidate_groups = sorted(candidate_group_cosine_spread_to_mean.items(), key=lambda group_spread: group_spread[1])

    already_found_words = []
    wrong_guesses_count = 0

    one_away_candidate_groups = []
    does_not_almost_match_one_away_candidate_groups_with_index = []

    def guess_candidate_group(candidate_group, already_found_words, one_away_candidate_groups):
        """
        Returns "CORRECT" | "ONE_AWAY" | "WRONG"
        """
        guessed_correctly = is_candidate_group_a_correct_guess(candidate_group, word_group_idx)
        if guessed_correctly:
            already_found_words += candidate_group

            # remove one away candidate groups that have any matching words in already found
            one_away_candidate_groups_with_already_found_words = list(
                filter(lambda word_group_with_index: any_matching_words_in_word_groups(word_group_with_index, already_found_words),
                       one_away_candidate_groups)
            )
            for one_away_candidate_group_with_already_found_words in one_away_candidate_groups_with_already_found_words:
                one_away_candidate_groups.remove(one_away_candidate_group_with_already_found_words)
            return "CORRECT"
        else:
            is_one_away = is_candidate_group_one_away(candidate_group, word_group_idx)

            if is_one_away:
                one_away_candidate_groups.append(candidate_group)

            if is_one_away:
                return "ONE_AWAY"
            else:
                return "WRONG"

    sorted_candidate_groups_with_index = list(enumerate(sorted_candidate_groups))
    # TODO: next_candidate_group is somewhat unreadable
    def next_candidate_group():
        if len(sorted_candidate_groups_with_index) == 0:
            return None

        while True:
            if len(one_away_candidate_groups) == 0 and len(does_not_almost_match_one_away_candidate_groups_with_index) > 0:
                candidate_group_with_index = does_not_almost_match_one_away_candidate_groups_with_index.pop(0)
                candidate_group_index = candidate_group_with_index[0]
                candidate_group = candidate_group_with_index[1]
            else:
                candidate_group_with_index = sorted_candidate_groups_with_index.pop(0)
                candidate_group_index = candidate_group_with_index[0]
                candidate_group = candidate_group_with_index[1][0]

            # prioritize guessing one away groups. queue groups that are not almost matching one aways to be guessed later
            if len(one_away_candidate_groups) > 0:
                almost_matches_a_one_away_candidate_group = False
                for one_away_candidate_group in one_away_candidate_groups:
                    if candidate_groups_almost_match(candidate_group, one_away_candidate_group):
                        almost_matches_a_one_away_candidate_group = True
                        break
                if almost_matches_a_one_away_candidate_group:
                    break
                else:
                    does_not_almost_match_one_away_candidate_groups_with_index.append((candidate_group_index, candidate_group))
            else:
                # keep pop from front of candidate groups sorted by embed vec spread until one is found 
                # that does not have any words in already_found_words
                if not any_matching_words_in_word_groups(candidate_group, already_found_words):
                    break

        return (candidate_group_index, candidate_group)

    candidate_group_with_index = next_candidate_group()
    while candidate_group_with_index != None:
        candidate_group_index = candidate_group_with_index[0]
        candidate_group = candidate_group_with_index[1]
        guess_state = guess_candidate_group(candidate_group, already_found_words, one_away_candidate_groups)

        if guess_state == "CORRECT":
            print(f"Guessed right!: {candidate_group} at {candidate_group_index}\n")
        elif guess_state == "ONE_AWAY":
            wrong_guesses_count += 1
            print(f"Guessed wrong: {candidate_group} at {candidate_group_index}. Is one away from being correct.\n")
        elif guess_state == "WRONG":
            wrong_guesses_count += 1
            print(f"Guess wrong: {candidate_group} at {candidate_group_index}.\n")
        else:
            raise ValueError("Should never hit this. If u did, u r a bad coder :(")

        # lost the game
        if wrong_guesses_count == max_number_wrong_guesses:
            break

        # won the game
        if len(already_found_words) == len(words):
            break

        candidate_group_with_index = next_candidate_group()

    if len(already_found_words) == len(words):
        print(f"You WIN!!! Found correct groups for these words: {already_found_words}")
    else:
        print(f"You lose. Found correct groups for these words: {already_found_words}")

    print(f"Num wrong guess: {wrong_guesses_count}")

if __name__ == "__main__":
    try:
        word_group_idx_file_path = sys.argv[1]
    except IndexError:
        raise ValueError("Must specify path to game json file containing word group index (i.e. `python nyt_connections.py example_nyt_connections.json`)")
    
    try:
        max_number_wrong_guesses = int(sys.argv[2])
    except IndexError:
        max_number_wrong_guesses = 4
    
    with open(word_group_idx_file_path) as word_group_idx_file:
        word_group_idx = json.load(word_group_idx_file)

    solve_connections(word_group_idx, max_number_wrong_guesses)