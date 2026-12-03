"""Tiny synthetic corpus + statements for the offline demo and tests. Not real evaluation data."""
from __future__ import annotations

DEMO_DOCUMENTS: list[dict[str, str]] = [
    {"id": "eiffel", "title": "Eiffel Tower",
     "text": "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was completed in 1889 for the World's Fair."},
    {"id": "kili", "title": "Mount Kilimanjaro",
     "text": "Mount Kilimanjaro is the highest mountain in Africa. It is located in Tanzania and is a dormant volcano."},
    {"id": "curie", "title": "Marie Curie",
     "text": "Marie Curie was a physicist and chemist born in Warsaw, Poland. She won Nobel Prizes in both physics and chemistry."},
    {"id": "amazon", "title": "Amazon River",
     "text": "The Amazon River flows through Peru, Colombia and Brazil before reaching the Atlantic Ocean."},
    {"id": "wall", "title": "Berlin Wall",
     "text": "The Berlin Wall fell in 1989, which led to the reunification of Germany in 1990."},
]

# (statement, expected_to_be_supported_by_the_synthetic_corpus)
DEMO_STATEMENTS: list[tuple[str, bool]] = [
    ("The Eiffel Tower is in Paris and was completed in 1889.", True),
    ("The Eiffel Tower is in Berlin and was completed in 1950.", False),
    ("Mount Kilimanjaro is in Tanzania and is the highest mountain in Africa.", True),
    ("Marie Curie was born in Madrid and won a Nobel Prize in literature.", False),
]
