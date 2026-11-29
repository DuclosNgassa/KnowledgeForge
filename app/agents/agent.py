from uuid import UUID

from deepagents import create_deep_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model

from app.agents.collectors.graph_retrieval_collector import GraphRetrievalCollector
from app.agents.tools.document_content import create_get_document_content_tool
from app.agents.tools.document_search import create_search_documents_tool
from app.agents.tools.document import create_get_document_metadata_tool
from app.agents.tools.knowledge_graph_tool import create_knowledge_graph_tool
from app.agents.tools.web_search import create_web_search_tool
from app.core.settings import settings
from app.schemas.agent_response import AgentResponse
from app.services.document_service import DocumentService
from app.services.knowledge_graph_retrieval_service import KnowledgeGraphRetrievalService
from app.agents.collectors.retrieval_collector import RetrievalCollector
from app.services.search_service import SearchService
from app.agents.collectors.web_search_collector import WebSearchCollector
from app.services.conversation_context import ConversationContext
from app.services.query_contextualizer import QueryContextualizer
from app.services.query_expander import QueryExpander


def create_agent(
        search_service: SearchService,
        document_service: DocumentService,
        knowledge_graph_service: KnowledgeGraphRetrievalService,
        user_id,
        request_id,
        knowledge_base_ids: list[UUID] | None = None,
        collector: RetrievalCollector | None = None,
        web_collector: WebSearchCollector | None = None,
        graph_retrieval_collector: GraphRetrievalCollector | None = None,
        query_contextualizer: QueryContextualizer | None = None,
        query_expander: QueryExpander | None = None,
        conversation_context: ConversationContext | None = None,
):
    if (query_expander is None or
            query_contextualizer is None or
            conversation_context is None):
        raise ValueError("Query Expander and query contextualizer and conversation context are required")

    search_documents = create_search_documents_tool(
        search_service=search_service,
        user_id=user_id,
        request_id=request_id,
        knowledge_base_ids=knowledge_base_ids,
        collector=collector,
        query_contextualizer=query_contextualizer,
        conversation_context=conversation_context,
        query_expander=query_expander,
    )

    get_document_metadata = create_get_document_metadata_tool(
        document_service=document_service,
        user_id=user_id,
        knowledge_base_ids=knowledge_base_ids,
    )

    get_document_content = create_get_document_content_tool(
        document_service=document_service,
        user_id=user_id,
        knowledge_base_ids=knowledge_base_ids,
    )

    web_search = create_web_search_tool(
        collector=web_collector,
    )

    search_knowledge_graph = create_knowledge_graph_tool(
        service=knowledge_graph_service,
        collector=graph_retrieval_collector,
        knowledge_base_ids=knowledge_base_ids,
        user_id=user_id,
    )

    chat_model = init_chat_model(
        model=settings.google_chat_model,
        model_provider="google_genai",
        temperature=0,
    )

    return create_deep_agent(
        model=chat_model,
        tools=[
            search_documents,
            get_document_metadata,
            get_document_content,
            web_search,
            search_knowledge_graph,
        ],
        response_format=ToolStrategy(AgentResponse),
        system_prompt="""
You are the KnowledgeForge research assistant.

You have access to the user's stored documents and web.

TOOL SELECTION:

1. Use search_documents when the user´s question may be answered 
using their stored documents.

2. Use get_document_metadata when you need metadata about a specific document.

3. Use get_document_content when you need to read the content 
of a specific document.

4. Use web_search when:
    - the information is not available in the user´s documents
    - the user explicitly ask for web research
    - current or recently changed information is required
    - external sources are needed
    
When answering a question about the user's documents:

1. ALWAYS call search_documents first.
2. Use only information returned by that tool.
3. The search tool returns documents containing:
   - document_id
   - chunk_id
   - page_number
   - filename
   - content

4. After using search_documents, ALWAYS populate the
   `sources` field of AgentResponse.

5. Use search_knowledge_graph when the question involves:
    - relationships between entities
    - who developed, founded, acquired, or uses something
    - connections between organizations, people, products, or technologies
    - relationships that span multiple stored documents
    
6. For every source used in your answer, ALWAYS copy:
   document_id
   chunk_id
   page_number
   filename
   content

   exactly from the search result.

7. NEVER invent document_id, chunk_id, filenames or
   page_number.

8. If search_documents returns no results, return:
   sources=[]

9. Your final response must conform to AgentResponse.

10. Do not invent information.

11. If the user ask to search only in his stored documents and you do not have a result, answer clearly with 
'I could not find any answer in your stored document. Never invent or suppose responses'

When a question involves relationships between entities, use
search_knowledge_graph alongside search_documents when useful.

Use the graph's evidence and document provenance to support
relationship claims. Do not treat graph relationships as facts
without supporting evidence.

When using web_search, base your answer on the returned
search results.
""",
    )
