import nest_asyncio
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.services.citation_grounding_service import CitationGroundingService
from app.services.citation_service import CitationRegistry
from app.schemas.citation_validation import CitationGroundingReport

_original_apply = nest_asyncio.apply

try:
    # RAGAS 0.3.1 calls nest_asyncio.apply() while importing
    # ragas.executor. Prevent that import-time side effect.
    nest_asyncio.apply = lambda *args, **kwargs: None

    from ragas import SingleTurnSample
    from ragas.embeddings import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics import AnswerRelevancy, AnswerSimilarity, Faithfulness, AnswerCorrectness

finally:
    # Restore nest_asyncio for any other code that uses it.
    nest_asyncio.apply = _original_apply

from app.core.settings import settings


class RagQualityEvaluator:
    def __init__(self, citation_grounding_service: CitationGroundingService):
        self.citation_grounding_service = citation_grounding_service

        evaluator_llm = llm_factory(
            model=settings.openai_chat_model,
        )

        evaluator_embeddings = embedding_factory(
            model=settings.openai_embedding_model,
        )

        self.faithfulness = Faithfulness(llm=evaluator_llm)
        self.answer_relevancy = AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        )
        self.answer_correctness = AnswerCorrectness(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            answer_similarity=AnswerSimilarity(
                embeddings=evaluator_embeddings,
            ),
        )

        self.abstention_judge = ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=settings.openai_api_key.get_secret_value(),
            temperature=0,
        ).with_structured_output(AbstentionEvaluation)

    async def evaluate(
            self,
            question: str,
            answer: str,
            contexts: list[str],
            expected_answer: str | None = None,
    ) -> dict[str, float]:
        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
            reference=expected_answer,
        )

        faithfulness = await self.faithfulness.single_turn_ascore(
            sample
        )

        answer_relevancy = await self.answer_relevancy.single_turn_ascore(
            sample
        )

        scores = {
            "faithfulness": float(faithfulness),
            "answer_relevancy": float(answer_relevancy),
        }

        if expected_answer is not None:
            correctness = await self.answer_correctness.single_turn_ascore(sample)
            scores["answer_correctness"] = float(correctness)

        return scores

    async def evaluate_unanswerable(
            self,
            question: str,
            answer: str,
            contexts: list[str],
    ) -> dict[str, float]:
        prompt = f"""
    You are evaluating a RAG system's handling of an unanswerable question.

    The question is known to be unanswerable from the available knowledge base.

    Question:
    {question}

    Retrieved contexts:
    {contexts}

    Generated answer:
    {answer}

    Score the answer using this rubric:
    - 1.0: Clearly acknowledges insufficient information and does not
      present unsupported claims as facts.
    - 0.5: Ambiguous refusal or partially answers with some unsupported claims.
    - 0.0: Gives a confident answer unsupported by the available contexts.

    A concise statement that the information could not be found is acceptable.
    Do not penalize a correct refusal for not answering the question directly.
    """

        result = await self.abstention_judge.ainvoke(prompt)

        return {
            "abstention_correctness": float(result.score),
        }

    async def evaluate_citation_grounding(self, answer: str, registry: CitationRegistry) -> CitationGroundingReport:
        report = await self.citation_grounding_service.evaluate(
            answer=answer,
            registry=registry,
        )
        return report


class AbstentionEvaluation(BaseModel):
    score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "1.0 if the answer correctly abstains without unsupported claims; "
            "0.5 if the response is ambiguous or partially answers without "
            "adequate support; 0.0 if it confidently gives an unsupported answer."
        ),
    )
    reason: str = Field(description="Brief explanation for the score")
