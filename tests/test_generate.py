import unittest

from generate import trim_clean_end


class TrimCleanEndTests(unittest.TestCase):
    def test_complete_sentence_is_unchanged(self):
        prompt = "Once upon a time"
        full = prompt + " there was a little girl."
        self.assertEqual(trim_clean_end(prompt, full), full)

    def test_balanced_dialogue_is_kept(self):
        prompt = "She said,"
        full = prompt + ' "Hello. How are you?"'
        self.assertEqual(trim_clean_end(prompt, full), full)

    def test_unclosed_quote_trims_to_previous_sentence(self):
        prompt = "Once upon a time"
        full = prompt + " there was a girl. She ran home. 'Alas! "
        self.assertEqual(
            trim_clean_end(prompt, full),
            prompt + " there was a girl. She ran home.",
        )

    def test_quote_opened_in_prompt_can_close(self):
        prompt = 'He said, "'
        full = prompt + 'Hello there."'
        self.assertEqual(trim_clean_end(prompt, full), full)

    def test_abbreviation_is_not_a_sentence_boundary(self):
        prompt = "Mr. Smith"
        full = prompt + " went home. Then he slept"
        self.assertEqual(
            trim_clean_end(prompt, full),
            "Mr. Smith went home.",
        )

    def test_fallback_does_not_cut_mid_word(self):
        prompt = "Once upon a time"
        full = prompt + " there was a lit"
        self.assertEqual(
            trim_clean_end(prompt, full),
            prompt + " there was a...",
        )

    def test_apostrophes_do_not_count_as_open_quotes(self):
        prompt = "The girls'"
        full = prompt + " toys didn't move. They stayed put."
        self.assertEqual(trim_clean_end(prompt, full), full)


if __name__ == "__main__":
    unittest.main()
