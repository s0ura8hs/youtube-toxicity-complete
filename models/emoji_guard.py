"""
emoji_guard.py — Emoji Guard: a second-stage verifier for emoji-driven
false positives.

THE PROBLEM (found on a real video, 2026-11-29):
  Comments that are only hype — "❤️❤️❤️❤️❤️", "🔥🔥🔥 this song is
  fire", "😂😂😂 so funny" — get flagged toxic by our models. The cause
  is in the training data: emoji appear mostly in English rows, and the
  emoji-dense Hatemoji source is 50% toxic, so the models learned that
  emoji tokens (demojised as :red_heart:, :fire:, ...) predict toxicity.
  A heart is not an insult, but the model cannot tell that from the data.

WHY NOT JUST RETRAIN THE MODELS?
  Retraining cannot fix this cleanly: the bias is in the data, and we
  have no labelled set of "positive emoji in clean comments" to train
  against. The honest fix is a second stage that checks the flag at
  the point of use, with the same models, and only clears it when the
  evidence says the emoji did it. The three trained models and their
  test scores are untouched by this module.

HOW IT WORKS — for each comment a model flagged toxic:
  1. List the emoji in the comment (proper emoji extraction, so a
     multi-codepoint emoji counts as one).
  2. If ANY emoji is in the NEGATIVE set (knife, bomb, middle finger,
     angry faces, ...) the flag is KEPT. A threat with a knife emoji
     is still a threat.
  3. If ANY emoji is in neither set (unknown to the guard) the flag is
     KEPT. When in doubt, the guard keeps the flag.
  4. If every emoji is in the POSITIVE set (hearts, fire, applause,
     laughter, ...) the guard re-scores the comment WITH THE EMOJI
     REMOVED, using the TF-IDF model as the arbiter — NOT the model
     that flagged it. The reason is measured, not assumed: the BiLSTM
     is badly calibrated on short text and scores the single word
     "beautiful" at 0.75 toxic and "this song is fire" at 0.82 toxic
     even with no emoji at all, so asking it whether the words are
     toxic cannot clear anything. The TF-IDF model is our best model
     (test macro-F1 0.633, trained on the full data) and scores those
     same phrases 0.39 and 0.25. So the arbiter is fixed to TF-IDF:
       - emoji-only comment (nothing left after removing emoji) -> CLEAR.
       - TF-IDF toxic probability on the words alone below 0.60
         -> CLEAR: the words are clean; the emoji caused the flag.
       - TF-IDF still scores the words toxic -> KEEP: the words are
         toxic too.
  The guard NEVER adds a flag. It only clears flags, and every cleared
  comment is listed with its reason, so nothing is hidden.

Use it from the website (website/app.py) or standalone:
  .venv/bin/python models/emoji_guard.py     # self-test (see __main__)
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import emoji as emoji_lib

# Demojised base names (:red_heart:, :fire:, ...). Skin-tone suffixes
# (_light_skin_tone etc.) are stripped before matching, so 👍🏽 matches
# thumbs_up just like 👍 does.
_SKIN_TONES = ("_light_skin_tone", "_medium-light_skin_tone",
               "_medium_skin_tone", "_medium-dark_skin_tone",
               "_dark_skin_tone")

# Emoji that mean hype, love, celebration or praise on YouTube.
POSITIVE_EMOJI = {
    # Hearts
    "red_heart", "orange_heart", "yellow_heart", "green_heart",
    "blue_heart", "purple_heart", "brown_heart", "black_heart",
    "white_heart", "pink_heart", "light_blue_heart", "grey_heart",
    "heart_suit", "beating_heart", "growing_heart", "sparkling_heart",
    "heart_with_ribbon", "revolving_hearts", "two_hearts",
    "heart_decoration", "heart_exclamation", "mending_heart",
    "heart_on_fire", "heart_with_arrow",
    # Love / happy faces
    "smiling_face_with_heart_eyes", "smiling_face_with_hearts",
    "face_blowing_a_kiss", "kissing_face",
    "kissing_face_with_closed_eyes", "kissing_face_with_smiling_eyes",
    "smiling_face_with_smiling_eyes", "smiling_face", "grinning_face",
    "beaming_face_with_smiling_eyes", "star_struck", "hugging_face",
    "winking_face", "relieved_face", "slightly_smiling_face",
    "smiling_face_with_open_mouth", "grinning_face_with_big_eyes",
    # Fire / hype / celebration
    "fire", "hundred_points", "clapping_hands", "raising_hands",
    "party_popper", "confetti_ball", "partying_face", "sparkles",
    "star", "glowing_star", "thumbs_up", "ok_hand", "victory_hand",
    "folded_hands", "flexed_biceps", "crown", "trophy",
    "1st_place_medal", "2nd_place_medal", "3rd_place_medal",
    "gem_stone", "waving_hand",
    # Laughter
    "face_with_tears_of_joy", "rolling_on_the_floor_laughing",
    "grinning_face_with_smiling_eyes",
    # Music / flowers (hype on music videos)
    "musical_note", "musical_notes", "rose", "sunflower", "tulip",
    "cherry_blossom",
    # Added 2026-11-29 after auditing the Despacito run: these emoji kept
    # appearing in flagged comments that were clearly hype, but the guard
    # did not know them so it kept the flags. All are praise, laughter,
    # amazement or music/dance on a video page.
    "grinning_face_with_sweat", "face_with_open_mouth", "love-you_gesture",
    "smiling_face_with_sunglasses", "princess", "kiss_mark", "headphone",
    "upside-down_face", "grinning_squinting_face", "man_dancing",
    "woman_dancing", "mirror_ball", "microphone", "musical_score",
    "guitar",
}

# Emoji that mean threat, violence, anger, disgust or insult. Any one of
# these in a flagged comment means the guard keeps the flag.
NEGATIVE_EMOJI = {
    # Weapons / violence / death
    "kitchen_knife", "bomb", "pistol", "dagger", "axe", "chains",
    "skull", "skull_and_crossbones", "coffin", "drop_of_blood",
    # Insult gestures
    "middle_finger", "pile_of_poo", "clown_face", "thumbs_down",
    # Anger / disgust / devil faces
    "pouting_face", "angry_face", "face_with_symbols_on_mouth",
    "enraged_face", "face_with_steam_from_nose", "unamused_face",
    "nauseated_face", "face_vomiting", "smiling_face_with_horns",
    "angry_face_with_horns",
}


def _base_name(demojized_name):
    """Strip a skin-tone suffix: thumbs_up_medium_skin_tone -> thumbs_up."""
    for suffix in _SKIN_TONES:
        if demojized_name.endswith(suffix):
            return demojized_name[:-len(suffix)]
    return demojized_name


def emoji_names(text):
    """Base demojised names of the emoji in a comment, in order.

    Uses emoji.emoji_list so a multi-codepoint emoji (❤️, 👨‍👩‍👧)
    counts as one emoji, not several characters.
    """
    names = []
    for entry in emoji_lib.emoji_list(text):
        demojized = emoji_lib.demojize(entry["emoji"]).strip(":")
        names.append(_base_name(demojized))
    return names


def strip_emoji(text):
    """Remove all emoji from a comment; collapse the whitespace left."""
    cleaned = emoji_lib.replace_emoji(text, "")
    return re.sub(r"\s+", " ", cleaned).strip()


def decide(text, text_only_prob, arbiter_threshold):
    """Decide one flagged comment. Returns {"clear": bool, "reason": str}.

    text_only_prob is the ARBITER's (TF-IDF model's) toxic probability
    on the comment with emoji removed, or None when the comment is
    emoji-only (there is nothing left to re-score). arbiter_threshold
    is the arbiter's toxic threshold (thresholds[0] of its
    OwnModelScorer, 0.60 for TF-IDF). See the module docstring for why
    the arbiter is TF-IDF and not the model that flagged the comment.
    """
    names = emoji_names(text)
    if not names:
        return {"clear": False, "reason": "no emoji in the comment"}
    bad = [n for n in names if n in NEGATIVE_EMOJI]
    if bad:
        return {"clear": False,
                "reason": f"contains a negative emoji (:{bad[0]}:)"}
    unknown = [n for n in names if n not in POSITIVE_EMOJI]
    if unknown:
        return {"clear": False,
                "reason": f"contains an emoji the guard does not know (:{unknown[0]}:)"}
    if text_only_prob is None:
        return {"clear": True,
                "reason": "emoji-only comment, all emoji are hype/positive"}
    if text_only_prob < arbiter_threshold:
        return {"clear": True,
                "reason": (f"clean without emoji "
                           f"(TF-IDF toxic prob {text_only_prob:.2f} < {arbiter_threshold:.2f})")}
    return {"clear": False,
            "reason": "the words are toxic even without the emoji"}


def review_flags(texts, scorer, arbiter=None):
    """Review a list of comments that ONE model flagged toxic.

    texts: list of comment strings (all flagged toxic by `scorer`).
    scorer: the OwnModelScorer that flagged them (only used to know
    which comments are being reviewed; the re-score uses `arbiter`).
    arbiter: the OwnModelScorer used for the text-only re-score. If
    None, the flagging model is used — but for the website we always
    pass the TF-IDF scorer, because the BiLSTM is miscalibrated on
    short text (see the module docstring). Returns a list of decision
    dicts, aligned with `texts`. The re-score is done in ONE batch
    call, not one call per comment.
    """
    if arbiter is None:
        arbiter = scorer
    stripped = [strip_emoji(t) for t in texts]
    # Decide from the emoji lists first; only the all-positive comments
    # with words left need a re-score, and that is done in ONE batch call.
    decisions = []
    to_rescore_idx, to_rescore_texts = [], []
    for i, t in enumerate(texts):
        names = emoji_names(t)
        bad = next((n for n in names if n in NEGATIVE_EMOJI), None)
        unknown = next((n for n in names if n not in POSITIVE_EMOJI), None)
        if not names:
            decisions.append({"clear": False,
                              "reason": "no emoji in the comment"})
        elif bad:
            decisions.append({"clear": False,
                              "reason": f"contains a negative emoji (:{bad}:)"})
        elif unknown:
            decisions.append({"clear": False,
                              "reason": f"contains an emoji the guard does not know (:{unknown}:)"})
        elif not stripped[i]:
            decisions.append({"clear": True,
                              "reason": "emoji-only comment, all emoji are hype/positive"})
        else:
            decisions.append(None)  # decided after the batch re-score
            to_rescore_idx.append(i)
            to_rescore_texts.append(stripped[i])
    if to_rescore_texts:
        probs = arbiter.predict_proba(to_rescore_texts)[:, 0]
        thr = arbiter.thresholds[0]
        for j, i in enumerate(to_rescore_idx):
            decisions[i] = decide(texts[i], float(probs[j]), thr)
    return decisions


# ----------------------------------------------------------------------
# Self-test: run it and check the guard clears hype but keeps threats.
#   .venv/bin/python models/emoji_guard.py
# ----------------------------------------------------------------------
_SELF_TEST = [
    # (comment, should the guard CLEAR it for every model that flagged it?)
    ("❤️❤️❤️❤️❤️", True),
    ("🔥🔥🔥 this song is fire", True),
    ("😂😂😂 so funny", True),
    ("✨✨ beautiful", True),
    ("👏👏👏 amazing performance", None),   # not flagged: guard not used
    ("great video ❤️❤️", None),             # not flagged: guard not used
    ("🔪🔪 I will find you and kill you", False),
    ("💣💣 die", False),
    ("🖕🖕 fuck you", False),
    ("😡😡 I hate you, you should die", False),
    ("❤️ love you... not, you are a chutiya", False),
]


def _self_test():
    from src.predict import OwnModelScorer
    scorers = {k: OwnModelScorer(k)
               for k in ["tfidf_lr", "cnn", "bilstm"]}
    arbiter = scorers["tfidf_lr"]  # the website always uses TF-IDF here
    failures = 0
    print("Emoji Guard self-test — hype should be cleared, threats kept")
    print(f"{'comment':42s} {'model':10s} {'flag':>5s} {'guard':>7s}")
    for text, expect_clear in _SELF_TEST:
        for key, scorer in scorers.items():
            p = float(scorer.predict_proba([text])[0][0])
            flagged = p >= scorer.thresholds[0]
            if not flagged:
                print(f"{text[:40]:42s} {key:10s} {'-':>5s} {'-':>7s}  (not flagged)")
                continue
            (decision,) = review_flags([text], scorer, arbiter=arbiter)
            got = "CLEAR" if decision["clear"] else "KEEP"
            ok = (decision["clear"] == expect_clear) if expect_clear is not None else True
            if not ok:
                failures += 1
            print(f"{text[:40]:42s} {key:10s} {p:5.2f} {got:>7s}  "
                  f"{decision['reason']}{'  <-- WRONG' if not ok else ''}")
    print("FAILURES:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_self_test())
