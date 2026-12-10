import unittest

from dynamic_prompts import expand_dynamic_prompt, preview_dynamic_prompt, public_library, wildcard_root_map


class DynamicPromptTests(unittest.TestCase):
    def test_random_preview_is_deterministic_for_seed(self):
        first = preview_dynamic_prompt("A {red|blue} __mobian/quality__", seed=42)
        second = preview_dynamic_prompt("A {red|blue} __mobian/quality__", seed=42)

        self.assertEqual(first.previews, second.previews)
        self.assertEqual(first.seed, 42)

    def test_random_preview_prefers_distinct_outputs_when_possible(self):
        preview = preview_dynamic_prompt(
            "{2$$speed lines|sparkles|wind trail|motion blur}, crisp details",
            seed=3,
            preview_count=4,
        )

        self.assertEqual(len(preview.previews), 4)
        self.assertEqual(len(set(preview.previews)), 4)

    def test_combinatorial_preview_is_capped(self):
        preview = preview_dynamic_prompt(
            "A {red|blue|green} {square|circle}",
            mode="combinatorial",
            preview_count=4,
            max_generations=6,
        )

        self.assertEqual(len(preview.previews), 4)
        self.assertIn("A red square", preview.previews)

    def test_expansion_honors_selected_preview_index(self):
        preview = preview_dynamic_prompt("A {red|blue} square", seed=7, preview_count=3)
        expansion = expand_dynamic_prompt(
            "A {red|blue} square",
            {
                "mode": "random",
                "expansion_seed": 7,
                "preview_count": 3,
                "selected_preview_index": 2,
            },
        )

        self.assertEqual(expansion.expanded_prompt, preview.previews[2])
        self.assertEqual(expansion.selected_preview_index, 2)

    def test_library_exposes_starter_templates(self):
        library = public_library()

        self.assertGreaterEqual(len(library["starter_templates"]), 3)
        self.assertGreaterEqual(len(library["categories"]), 5)

    def test_custom_empty_library_payload_is_respected(self):
        library = public_library(categories=[], starter_templates=[])
        root_map = wildcard_root_map({})

        self.assertEqual(library["categories"], [])
        self.assertEqual(library["starter_templates"], [])
        self.assertEqual(root_map, {"": [{}]})


if __name__ == "__main__":
    unittest.main()