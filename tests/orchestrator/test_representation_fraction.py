from nyxzos.orchestrator.representation import adapt_output
from nyxzos.train.recipes import reverse_digits, unreverse_output


def test_reverse_answer_leaves_fractions_like_training():
    rep = {"reverse_answer": True}
    for ans in ("12/5", "-12/5", "3.75"):
        assert reverse_digits(ans) == ans
        assert adapt_output(" " + ans, rep) == " " + ans
        assert unreverse_output(" " + ans) == " " + ans


def test_reverse_answer_still_unreverses_integers_and_negatives():
    rep = {"reverse_answer": True}
    for ans in ("120", "-53", "7"):
        assert adapt_output(" " + reverse_digits(ans), rep) == " " + ans
        assert unreverse_output(" " + reverse_digits(ans)) == " " + ans
