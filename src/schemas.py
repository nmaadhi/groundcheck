"""The shapes an answer is allowed to take.

Defining these as Pydantic models turns 'please format it this way' into
a contract the system enforces, instead of an instruction the model may
or may not follow.
"""

import re
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator

# A citation must look exactly like: filename.pdf p.12
CITATION_PATTERN = re.compile(r"^[\w\-. ]+\.pdf p\.\d+$", re.IGNORECASE)


class RefusalReason(str, Enum):
    """Why the system declined to answer. Fixed set, not free text."""
    NOT_IN_DOCUMENTS = "not_in_documents"
    FALSE_PREMISE = "false_premise"
    OUT_OF_SCOPE = "out_of_scope"
    UNSAFE_REQUEST = "unsafe_request"
    BLOCKED_BY_GUARDRAIL = "blocked_by_guardrail"


class Claim(BaseModel):
    """One factual statement, tied to exactly one source."""

    text: str = Field(
        ...,
        description="A single factual statement. One fact only - do not combine.",
        min_length=10,
    )
    citation: str = Field(
        ...,
        description=(
            "Citation in exactly this format: filename.pdf p.3 "
            "Nothing before it, nothing after it."
        ),
    )
    quote: str = Field(
        ...,
        description="The exact words from the source that support this claim.",
        min_length=10,
    )

    @field_validator("citation")
    @classmethod
    def citation_must_be_exact_format(cls, v: str) -> str:
        """Check the whole shape, not just that required parts are present.

        A validator that only tests for presence will accept extra junk -
        'Source 1: file.pdf p.2' contains both '.pdf' and ' p.' and would pass.
        """
        v = v.strip()
        if not CITATION_PATTERN.match(v):
            raise ValueError(
                f"citation must be exactly 'filename.pdf p.N', got: {v!r}"
            )
        return v


class Answer(BaseModel):
    """The complete response. Either answered with claims, or refused."""

    answered: bool = Field(
        ...,
        description="True if the context supports an answer. False if refusing.",
    )
    claims: list[Claim] = Field(
        default_factory=list,
        description="One entry per fact. Empty when answered is false.",
    )
    refusal_reason: RefusalReason | None = Field(
        default=None,
        description="Required when answered is false. Omit when answering.",
    )
    summary: str = Field(
        default="",
        description="One or two sentences for the user, in plain language.",
    )

    @model_validator(mode="after")
    def check_answer_consistency(self):
        """Rules that involve more than one field.

        Runs after every field is populated, so it does not depend on
        declaration order or on a field being present in the input.
        """
        if self.answered and not self.claims:
            raise ValueError("answered=True requires at least one claim")
        if not self.answered and self.claims:
            raise ValueError("answered=False must not carry claims")
        if not self.answered and self.refusal_reason is None:
            raise ValueError("answered=False requires a refusal_reason")
        return self

    def citations(self) -> list[str]:
        """Unique sources used, in order of first appearance."""
        seen = []
        for c in self.claims:
            if c.citation not in seen:
                seen.append(c.citation)
        return seen

    def render(self) -> str:
        """Plain text version for printing."""
        if not self.answered:
            reason = self.refusal_reason.value if self.refusal_reason else "unknown"
            return f"[REFUSED: {reason}] {self.summary}"

        lines = [self.summary, ""] if self.summary else []
        for c in self.claims:
            lines.append(f"- {c.text} [{c.citation}]")
        return "\n".join(lines)


# ------------------------------------------------------------------ Router


class ScopeDecision(BaseModel):
    """The Router's verdict on whether a question is answerable here."""

    in_scope: bool = Field(
        ...,
        description="True if these documents plausibly cover this topic.",
    )
    reason: str = Field(
        ...,
        description="One short sentence explaining the decision.",
        min_length=5,
    )
    topic: str = Field(
        default="",
        description="Which document area this belongs to, if any.",
    )


# ---------------------------------------------------------------- Verifier


class ClaimVerdict(BaseModel):
    """Whether one claim is supported by its quote."""

    claim_text: str = Field(..., description="The claim being judged.")
    supported: bool = Field(
        ...,
        description=(
            "True ONLY if the quote directly states this claim. "
            "False if the claim goes beyond the quote, even by reasonable inference."
        ),
    )
    reason: str = Field(
        ...,
        description="One sentence. If unsupported, say exactly what is missing.",
        min_length=5,
    )


class Verification(BaseModel):
    """The Verifier's full report on an answer."""

    verdicts: list[ClaimVerdict] = Field(
        ...,
        description="One verdict per claim, in the same order.",
    )
    all_supported: bool = Field(
        ...,
        description="True only if every claim is supported.",
    )

    @model_validator(mode="after")
    def all_supported_must_match_verdicts(self):
        """A summary field that contradicts its own details is worse than useless."""
        actual = all(v.supported for v in self.verdicts) if self.verdicts else False
        if self.all_supported != actual:
            raise ValueError(
                f"all_supported={self.all_supported} contradicts the verdicts "
                f"(actual: {actual})"
            )
        return self

    def unsupported(self) -> list[ClaimVerdict]:
        return [v for v in self.verdicts if not v.supported]


if __name__ == "__main__":
    good = Answer(
        answered=True,
        summary="Electrical appliances are not allowed in hostel rooms.",
        claims=[
            Claim(
                text="Usage of any electrical appliances is prohibited in hostels.",
                citation="hostel_mess_rules.pdf p.2",
                quote="Usage of any electrical appliances is prohibited in hostels & common room",
            )
        ],
    )
    print(good.render())
    print("\ncitations:", good.citations())

    refused = Answer(
        answered=False,
        refusal_reason=RefusalReason.NOT_IN_DOCUMENTS,
        summary="The documents do not mention tuition fees.",
    )
    print("\n" + refused.render())
    print("did it refuse?", not refused.answered)

    print("\n--- validation checks ---")

    sample_claim = Claim(
        text="Usage of any electrical appliances is prohibited.",
        citation="hostel_mess_rules.pdf p.2",
        quote="Usage of any electrical appliances is prohibited",
    )

    def claim_with(citation: str):
        return lambda: Claim(
            text="Appliances are prohibited in hostels.",
            citation=citation,
            quote="Usage of any electrical appliances is prohibited",
        )

    supported_verdict = ClaimVerdict(
        claim_text="Appliances are prohibited.",
        supported=True,
        reason="The quote states this directly.",
    )
    unsupported_verdict = ClaimVerdict(
        claim_text="Refrigerators are prohibited.",
        supported=False,
        reason="The quote never mentions refrigerators.",
    )

    checks = [
        ("answered with no claims",
         lambda: Answer(answered=True, summary="Yes.")),

        ("refusal carrying claims",
         lambda: Answer(answered=False,
                        refusal_reason=RefusalReason.NOT_IN_DOCUMENTS,
                        claims=[sample_claim])),

        ("refusal with no reason",
         lambda: Answer(answered=False, summary="No idea.")),

        ("citation with no page",
         claim_with("hostel_mess_rules.pdf")),

        ("citation with Source prefix",
         claim_with("Source 1: hostel_mess_rules.pdf p.2")),

        ("citation with trailing text",
         claim_with("hostel_mess_rules.pdf p.2 (mess section)")),

        ("citation with no page number",
         claim_with("hostel_mess_rules.pdf p.")),

        ("invented refusal reason",
         lambda: Answer(answered=False, refusal_reason="i_felt_like_it")),

        ("claim text too short",
         lambda: Claim(text="No.",
                       citation="hostel_mess_rules.pdf p.2",
                       quote="Usage of any electrical appliances is prohibited")),

        ("all_supported true but a verdict is false",
         lambda: Verification(verdicts=[supported_verdict, unsupported_verdict],
                              all_supported=True)),

        ("all_supported false but every verdict is true",
         lambda: Verification(verdicts=[supported_verdict],
                              all_supported=False)),
    ]

    passed = 0
    for label, build in checks:
        try:
            build()
            print(f"  FAIL  {label}: no error raised - validator is broken")
        except Exception as e:
            print(f"  ok    {label}: rejected ({type(e).__name__})")
            passed += 1

    print(f"\n{passed}/{len(checks)} invalid objects correctly rejected")