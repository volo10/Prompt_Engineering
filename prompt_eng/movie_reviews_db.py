"""
Movie Reviews Database
======================

A collection of short movie review sentences with sentiment labels.
Contains 50 reviews: 25 positive and 25 negative.

The reviews are categorized by difficulty:
- Easy: Clear positive/negative sentiment
- Medium: Some nuance or mixed signals  
- Hard: Sarcasm, negations, or ambiguous phrasing
"""

# Database of movie reviews with ground truth classifications
MOVIE_REVIEWS = [
    # ============================================================================
    # POSITIVE REVIEWS - Clear sentiment
    # ============================================================================
    {"text": "This film is an absolute masterpiece of storytelling.", "label": "positive", "id": 1, "difficulty": "easy"},
    {"text": "Breathtaking visuals and an unforgettable soundtrack.", "label": "positive", "id": 2, "difficulty": "easy"},
    {"text": "The acting was phenomenal, especially the lead performance.", "label": "positive", "id": 3, "difficulty": "easy"},
    {"text": "A heartwarming tale that left me smiling for hours.", "label": "positive", "id": 4, "difficulty": "easy"},
    {"text": "Edge-of-your-seat thriller with unexpected twists.", "label": "positive", "id": 5, "difficulty": "easy"},
    {"text": "Best movie I've seen this year, absolutely brilliant.", "label": "positive", "id": 6, "difficulty": "easy"},
    {"text": "Touching and beautifully crafted from start to finish.", "label": "positive", "id": 7, "difficulty": "easy"},
    {"text": "The chemistry between the actors was electric.", "label": "positive", "id": 8, "difficulty": "easy"},
    {"text": "A cinematic experience that exceeded all expectations.", "label": "positive", "id": 9, "difficulty": "easy"},
    {"text": "Hilarious comedy with sharp wit and perfect timing.", "label": "positive", "id": 10, "difficulty": "easy"},
    {"text": "Visually stunning with a deeply moving narrative.", "label": "positive", "id": 11, "difficulty": "easy"},
    {"text": "This director has outdone themselves with this one.", "label": "positive", "id": 12, "difficulty": "easy"},
    {"text": "Perfect blend of action, humor, and heart.", "label": "positive", "id": 13, "difficulty": "easy"},
    {"text": "A must-see film that will leave you inspired.", "label": "positive", "id": 14, "difficulty": "easy"},
    {"text": "Incredible performance that deserves every award.", "label": "positive", "id": 15, "difficulty": "easy"},
    
    # ============================================================================
    # NEGATIVE REVIEWS - Clear sentiment
    # ============================================================================
    {"text": "Complete waste of two hours of my life.", "label": "negative", "id": 16, "difficulty": "easy"},
    {"text": "The plot was confusing and made no sense whatsoever.", "label": "negative", "id": 17, "difficulty": "easy"},
    {"text": "Terrible acting that ruined what could have been good.", "label": "negative", "id": 18, "difficulty": "easy"},
    {"text": "Boring and predictable from the very first scene.", "label": "negative", "id": 19, "difficulty": "easy"},
    {"text": "The worst movie I have ever had to sit through.", "label": "negative", "id": 20, "difficulty": "easy"},
    {"text": "Disappointing sequel that fails to capture the original magic.", "label": "negative", "id": 21, "difficulty": "easy"},
    {"text": "Painfully slow pacing with no payoff at the end.", "label": "negative", "id": 22, "difficulty": "easy"},
    {"text": "Cringeworthy dialogue that made me want to leave.", "label": "negative", "id": 23, "difficulty": "easy"},
    {"text": "A total disaster of a film with no redeeming qualities.", "label": "negative", "id": 24, "difficulty": "easy"},
    {"text": "Overrated and overhyped, definitely not worth watching.", "label": "negative", "id": 25, "difficulty": "easy"},
    {"text": "The special effects looked cheap and unconvincing.", "label": "negative", "id": 26, "difficulty": "easy"},
    {"text": "Wasted potential with lazy writing and poor direction.", "label": "negative", "id": 27, "difficulty": "easy"},
    {"text": "Insufferably long with unnecessary filler scenes.", "label": "negative", "id": 28, "difficulty": "easy"},
    {"text": "A forgettable mess that I regret watching.", "label": "negative", "id": 29, "difficulty": "easy"},
    {"text": "Uninspired remake that adds nothing new to the original.", "label": "negative", "id": 30, "difficulty": "easy"},
    
    # ============================================================================
    # TRICKY/AMBIGUOUS REVIEWS - Medium difficulty (mixed signals)
    # ============================================================================
    {"text": "Not bad, but I expected more from the acclaimed director.", "label": "negative", "id": 31, "difficulty": "medium"},
    {"text": "The ending saved an otherwise mediocre experience.", "label": "positive", "id": 32, "difficulty": "medium"},
    {"text": "Despite some flaws, I found myself enjoying it.", "label": "positive", "id": 33, "difficulty": "medium"},
    {"text": "It wasn't terrible, just painfully average.", "label": "negative", "id": 34, "difficulty": "medium"},
    {"text": "Started strong but completely fell apart in the third act.", "label": "negative", "id": 35, "difficulty": "medium"},
    {"text": "Not as good as the book, but still quite enjoyable.", "label": "positive", "id": 36, "difficulty": "medium"},
    {"text": "The twist was predictable but still somehow satisfying.", "label": "positive", "id": 37, "difficulty": "medium"},
    {"text": "Beautiful visuals couldn't save the weak storyline.", "label": "negative", "id": 38, "difficulty": "medium"},
    {"text": "Flawed but charming, with moments of genuine brilliance.", "label": "positive", "id": 39, "difficulty": "medium"},
    {"text": "Tried too hard to be clever and ended up being pretentious.", "label": "negative", "id": 40, "difficulty": "medium"},
    
    # ============================================================================
    # CHALLENGING REVIEWS - Hard difficulty (negations, sarcasm, irony)
    # ============================================================================
    {"text": "I couldn't believe how good this movie turned out to be.", "label": "positive", "id": 41, "difficulty": "hard"},
    {"text": "Surprisingly not awful, which is the best I can say.", "label": "negative", "id": 42, "difficulty": "hard"},
    {"text": "I never thought I'd enjoy a remake this much.", "label": "positive", "id": 43, "difficulty": "hard"},
    {"text": "Oh great, another formulaic superhero origin story.", "label": "negative", "id": 44, "difficulty": "hard"},
    {"text": "Yeah right, as if this deserves any awards.", "label": "negative", "id": 45, "difficulty": "hard"},
    {"text": "Against all odds, this film actually delivers.", "label": "positive", "id": 46, "difficulty": "hard"},
    {"text": "The only scary thing about this horror movie was how bad it was.", "label": "negative", "id": 47, "difficulty": "hard"},
    {"text": "Who knew a movie about accounting could be this thrilling?", "label": "positive", "id": 48, "difficulty": "hard"},
    {"text": "I wish I could unwatch this terrible experience.", "label": "negative", "id": 49, "difficulty": "hard"},
    {"text": "Exceeded my low expectations and became a favorite.", "label": "positive", "id": 50, "difficulty": "hard"},
]


from typing import Dict, List, Optional


def get_all_reviews() -> List[Dict]:
    """Return all movie reviews."""
    return MOVIE_REVIEWS.copy()


def get_reviews_by_label(label: str) -> List[Dict]:
    """Return reviews filtered by label (positive/negative)."""
    return [r for r in MOVIE_REVIEWS if r["label"] == label]


def get_reviews_by_difficulty(difficulty: str) -> List[Dict]:
    """Return reviews filtered by difficulty (easy/medium/hard)."""
    return [r for r in MOVIE_REVIEWS if r.get("difficulty") == difficulty]


def get_review_by_id(review_id: int) -> Optional[Dict]:
    """Return a specific review by ID."""
    for review in MOVIE_REVIEWS:
        if review["id"] == review_id:
            return review
    return None


def get_dataset_stats() -> Dict:
    """Return statistics about the dataset."""
    positive = len(get_reviews_by_label("positive"))
    negative = len(get_reviews_by_label("negative"))
    easy = len(get_reviews_by_difficulty("easy"))
    medium = len(get_reviews_by_difficulty("medium"))
    hard = len(get_reviews_by_difficulty("hard"))
    
    return {
        "total": len(MOVIE_REVIEWS),
        "positive": positive,
        "negative": negative,
        "balance": f"{positive}/{negative}",
        "by_difficulty": {
            "easy": easy,
            "medium": medium,
            "hard": hard
        }
    }


if __name__ == "__main__":
    stats = get_dataset_stats()
    print(f"Movie Reviews Database Statistics:")
    print(f"  Total reviews: {stats['total']}")
    print(f"  Positive reviews: {stats['positive']}")
    print(f"  Negative reviews: {stats['negative']}")
    print(f"  By difficulty: {stats['by_difficulty']}")
    print(f"\nSample reviews:")
    for review in MOVIE_REVIEWS[:5]:
        print(f"  [{review['label'].upper()}] [{review['difficulty']}] {review['text']}")

