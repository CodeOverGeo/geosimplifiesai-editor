def test_ci_catches_a_failing_test():
    # Deliberately failing: proves CI goes red. This PR is closed without merging.
    assert 1 + 1 == 3, "deliberate failure to check CI blocks a broken test"
