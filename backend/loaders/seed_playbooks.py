# WHAT: Saves four starter playbooks so the script step has something to learn from on day
#       one: women and hijab, Quran authorship, the case for prophethood, and the age of
#       Aisha. Run once: python -m loaders.seed_playbooks
# WHY:  The library should not start empty. These are written by hand in fresh words from
#       how the Yaqeen Institute, Imam Tom Facchine, Dalia Mogahed and IERA structure their
#       answers (read 20 Dec 2026). They hold moves only. The listed factual claims are
#       recorded as unverified and are never used as facts by the script step.
# HOW:  Builds Playbook objects and calls save_playbook(). Skips any question_type that is
#       already saved, so running it twice is harmless. Add your own with add_playbook.py.

from app import database
from app.models import PlaybookRow
from engine.playbooks import list_playbooks, save_playbook
from engine.schemas import Playbook

SEEDS = [
    (Playbook(
        question_type="women_and_hijab",
        title="Is Islam oppressing women through dress rules?",
        the_question="Does Islam oppress Muslim women by making them cover and denying them freedom?",
        verdict_style="Says in the opening seconds that the accusation is mistaken, then promises to show why in a few steps.",
        premise_breaks=[
            "Covering is treated as proof of oppression, but what matters is who makes the decision",
            "Cultural enforcement by some governments or families is mistaken for what the religion commands",
            "Individual verses are read without the rest of the text",
        ],
        concession="Admits that some women are forced to cover, says that is wrong, and that the Quran's own rule against compulsion in religion is against it.",
        reasoning_moves=[
            "Apply the critic's logic to other things women freely choose and show it leads somewhere absurd",
            "Separate 'is it commanded' from 'may it be forced'",
            "Point out that spiritual worth in the Quran is based on righteousness, not gender",
            "Ask who benefits from the picture of the oppressed Muslim woman",
        ],
        hooks=["Open by saying the claim sounds simple but fails in three steps"],
        punchlines=["End by turning the question into 'who gets to decide what a woman wears?'"],
        tone_notes="Confident and direct, warm toward women who wear it and those who do not, never mocking the critic.",
        factual_claims_made=["Claims about survey results on how many women choose it (unverified)"],
    ), "https://yaqeeninstitute.org/watch/series/snapshots-with-imam-tom-facchine/debunking-the-myth-of-the-oppressed-muslim-woman-snapshots-with-imam-tom-facchine"),
    (Playbook(
        question_type="quran_authorship",
        title="How can you say the Quran is from God and not written by people?",
        the_question="How can anyone prove the Quran is the word of God and not written by humans?",
        verdict_style="Frames it as two options, divine or human, and says the evidence points to one of them, so the viewer knows the direction early.",
        premise_breaks=[
            "Demanding a mathematical proof of a belief-level claim, when what is offered is the best explanation",
            "Assuming the only options are 'proof' or 'blind faith'",
        ],
        concession="Admits that a believer's reasons are not a proof that forces a skeptic, and that skeptics offer other explanations.",
        reasoning_moves=[
            "The Quran itself invites a challenge: if you doubt it, bring something like it",
            "Walk through the other explanations (invented by Muhammad, borrowed from earlier texts) and say why each is hard to hold",
            "Note that it was delivered orally over years in answer to live events yet stayed consistent, so revision was not available to an author",
            "Compare to earlier miracles tied to one time and place, versus a text that is still here to examine",
        ],
        hooks=["Open with the question exactly as a skeptic would ask it, then say there is a fair way to weigh it"],
        punchlines=["Close by inviting the viewer to read it and judge the challenge for themselves"],
        tone_notes="Calm, confident, intellectually honest about what is proof and what is best explanation.",
        factual_claims_made=["Claims that the best Arab poets of the time could not answer the challenge (unverified)"],
    ), "https://yaqeeninstitute.org/read/paper/introduction-to-ijaz-al-quran-the-miraculous-nature-of-the-quran"),
    (Playbook(
        question_type="prophethood_evidence",
        title="How can you claim Muhammad was a prophet?",
        the_question="What reasons do Muslims give for believing Muhammad was a prophet?",
        verdict_style="Says up front that the reasons are strong for believers and lays them out as a short list.",
        premise_breaks=[
            "Treating 'no scientific proof' as the end of the question, when history is mostly accepted on testimony",
        ],
        concession="Admits that belief in prophethood is a conclusion about the unseen, not something history alone can force.",
        reasoning_moves=[
            "Argue by elimination: dishonest, mistaken or truthful, and show why the first two fit the record badly",
            "Point to his reputation for honesty even among opponents before the message",
            "Point to what he gave up and endured rather than gained",
            "Point to moments where he refused to exploit a convenient coincidence",
        ],
        hooks=["Open with a plain question: what would a liar or a deluded man have done differently?"],
        punchlines=["End by asking which explanation fits all the facts best"],
        tone_notes="Steady, respectful, evidence-minded.",
        factual_claims_made=["Specific prophecy claims and historian quotes (unverified)"],
    ), "https://iera.org/how-do-we-know-muhammad-peace-be-upon-him-is-a-prophet-of-god/"),
    (Playbook(
        question_type="age_of_aisha",
        title="The Prophet's marriage to Aisha: how do Muslims respond?",
        the_question="How can Muslims defend the Prophet's marriage to a young Aisha?",
        verdict_style="Opens by saying the criticism judges the past by today's standards, then asks the viewer to look at the facts.",
        premise_breaks=[
            "Applying modern age-of-marriage norms to the seventh century without asking what was normal then",
            "Treating the number in one report as settled when its exact wording and context are discussed by scholars",
            "Ignoring that modern laws themselves differ from place to place",
        ],
        concession="Admits that the topic is uncomfortable today and that scholars disagree on parts of it.",
        reasoning_moves=[
            "Ask what childhood and adulthood meant in that time and place",
            "Separate a marriage contract from living together",
            "Separate unchanging moral principles from judgments that depend on circumstances",
            "Note that Muslim scholars themselves debate the reports and do not all read them the same way",
        ],
        hooks=["Open by naming the objection directly and saying it needs history, not outrage"],
        punchlines=["Close on the question of whether judging every era by one standard is fair"],
        tone_notes="Careful, serious, honest about disagreement. This topic needs the most review before publishing.",
        factual_claims_made=["Historical marriage-age claims for other societies (unverified, needs sources)"],
    ), "https://yaqeeninstitute.org/read/paper/understanding-aishas-age-an-interdisciplinary-approach"),
]


def main():
    PlaybookRow.__table__.create(bind=database.engine, checkfirst=True)
    have = {r.question_type for r in list_playbooks()}
    for pb, url in SEEDS:
        if pb.question_type in have:
            print(f"skip   {pb.question_type} (already saved)")
        else:
            print(f"saved  {pb.question_type} as #{save_playbook(pb, source_url=url)}")


if __name__ == "__main__":
    main()
