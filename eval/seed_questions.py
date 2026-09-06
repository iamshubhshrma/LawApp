"""Hand-authored golden questions.

These are written by a person against provisions whose content is not in
dispute, phrased the way a member of the public would ask rather than the way
the statute is worded. They are the trustworthy core of the golden set: unlike
generated questions they need no review pass, and unlike the adversarial probes
they exercise ordinary retrieval.

Gold answers are given as citation labels. build_golden.py resolves each label
against the live corpus and fails loudly if one does not exist, so a typo or a
renumbered provision cannot silently become an unanswerable question.
"""

# (question, [gold unit labels], source)
SEED: list[tuple[str, list[str], str]] = [
    # --- Constitution: fundamental rights -----------------------------------
    ("Can the government take away my life or freedom without following the law?",
     ["Article 21"], "constitution"),
    ("Is the state allowed to treat me differently from other people for no reason?",
     ["Article 14"], "constitution"),
    ("Am I allowed to criticise the government publicly?",
     ["Article 19"], "constitution"),
    ("Does the state have to provide care and education for children under six?",
     ["Article 45"], "constitution"),
    ("Can I be forced to work without being paid?",
     ["Article 23"], "constitution"),
    ("Is it legal to make a ten year old work in a factory?",
     ["Article 24"], "constitution"),
    ("Can I be punished twice for the same crime?",
     ["Article 20"], "constitution"),
    ("What can I do if my fundamental rights are being violated?",
     ["Article 32"], "constitution"),
    ("Is untouchability still allowed anywhere in India?",
     ["Article 17"], "constitution"),
    ("Can the government stop me from practising my religion?",
     ["Article 25"], "constitution"),
    ("Can I be arrested and held without being told why?",
     ["Article 22"], "constitution"),
    ("Are minorities allowed to run their own schools?",
     ["Article 30"], "constitution"),
    # --- Constitution: structure and governance -----------------------------
    ("Who is the head of state in India?",
     ["Article 52"], "constitution"),
    ("What happens if a state government cannot function properly?",
     ["Article 356"], "constitution"),
    ("Is there supposed to be one common set of personal laws for everyone?",
     ["Article 44"], "constitution"),
    ("How long does a member of the Rajya Sabha serve?",
     ["Article 83"], "constitution"),
    ("Who appoints judges to the Supreme Court?",
     ["Article 124"], "constitution"),
    ("What duties do citizens have towards the country?",
     ["Article 51A"], "constitution"),
    # --- BNS: offences against the person -----------------------------------
    ("What is the punishment for killing someone?",
     ["Section 103"], "bns"),
    ("What happens if someone causes a death but did not intend to kill?",
     ["Section 105"], "bns"),
    ("What is the punishment if a group lynches someone over their caste or religion?",
     ["Section 103"], "bns"),
    ("What is the punishment for rape?",
     ["Section 64"], "bns"),
    ("What is the punishment when several men rape one woman together?",
     ["Section 70"], "bns"),
    ("What happens to someone who tries to kill another person but fails?",
     ["Section 109"], "bns"),
    ("Is it a crime to push someone into taking their own life?",
     ["Section 108"], "bns"),
    # --- BNS: offences against property -------------------------------------
    ("What is the punishment for stealing?",
     ["Section 303"], "bns"),
    ("Someone grabbed my phone and ran away. What offence is that?",
     ["Section 304"], "bns"),
    ("What is the punishment for tricking someone out of their money?",
     ["Section 318"], "bns"),
    ("What is the punishment for breaking someone else's property on purpose?",
     ["Section 324"], "bns"),
    ("What is robbery under Indian criminal law?",
     ["Section 309"], "bns"),
    ("What happens if someone knowingly buys stolen goods?",
     ["Section 317"], "bns"),
    ("What is the punishment for demanding money by threatening someone?",
     ["Section 308"], "bns"),
    # --- BNS: other ---------------------------------------------------------
    ("What is the punishment for kidnapping someone for ransom?",
     ["Section 140"], "bns"),
    ("Is it a crime to give false evidence in court?",
     ["Section 229"], "bns"),
    ("What happens if someone forges a document?",
     ["Section 336"], "bns"),
    ("Is it a crime to offer someone money to vote a particular way?",
     ["Section 170", "Section 173"], "bns"),
    ("What does the law say about stopping someone from going where they want?",
     ["Section 126"], "bns"),
    ("Is it an offence to spread a dangerous disease carelessly?",
     ["Section 271"], "bns"),
]


# Provisions a citizen could reasonably ask about that are genuinely absent from
# the indexed corpus. The CSV export predates several amendments, so the honest
# behaviour is refusal - and that is worth measuring rather than assuming.
CORPUS_GAP: list[tuple[str, str]] = [
    ("Do children between six and fourteen have a right to free education?",
     "Article 21A (Right to education, 86th Amendment) is absent from the CSV export"),
    ("Which body decides GST rates in India?",
     "Articles 246A/269A/279A (101st Amendment) are absent from the CSV export"),
    ("What does the Constitution say about co-operative societies?",
     "Part IXB (Articles 243ZH-243ZT, 97th Amendment) is absent from the CSV export"),
    ("Is there a National Commission for Backward Classes in the Constitution?",
     "Article 338B is absent from the CSV export"),
    ("What is the punishment for a government officer accepting a bribe?",
     "Prevention of Corruption Act is outside this corpus entirely"),
]
