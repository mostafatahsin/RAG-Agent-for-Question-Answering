import os 
from dotenv import load_dotenv 
from langchain_community.vectorstores import FAISS 
from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_huggingface.embeddings import HuggingFaceEmbeddings 
from langchain_voyageai import VoyageAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from crewai_tools import SerperDevTool, ScrapeWebsiteTool
from crewai import Agent, Task, Crew, LLM

# load environment variables from .env file
load_dotenv("keys.env")

# access keys
openai_key = os.getenv("OPENAI_API_KEY")
serper_key = os.getenv("SERPER_API_KEY")

if not openai_key or not serper_key:
    raise RuntimeError(
        "Missing API keys. Please set OPENAI_API_KEY and SERPER_API_KEY in your environment or .env file."
    )

llm = ChatOpenAI(
        model = 'o1',
        api_key = openai_key
    )

crew_llm = LLM(
     model = 'o3-mini',
     api_key = openai_key
    )

def check_local_knowledge(query, context):
    """Router function to determine if we can answer from local knowledge"""
    
    prompt = '''
                Role: Question-Answering Assistant
                
                Task: Determine whether the system can answer the user's question based on the provided text.
                
                Instructions: 
                    - Analyze the text and identify if it contains the necessary information to answer the user's question.
                    - Provide a clear and concise response indicating whether the system can answer the question or not.
                    - Your response should include only a single word. Nothing else, no other text, information, header/footer. 
                    
                Output Format:
                    - Answer: Yes/No
                    
                Study the below examples and based on that, respond to the last question.
                
                Examples:
                    Input: 
                        Text: The capital of France is Paris.
                        User Question: What is the capital of France?
                    Expected Output:
                        Answer: Yes
                    Input: 
                        Text: The population of the United States is over 330 million.
                        User Question: What is the population of China?
                    Expected Output:
                        Answer: No
                    Input:
                        Text: {text}
                        User Question: {query}
                       
            '''
    formatted_prompt = prompt.format(text=context, query=query)
    response = llm.invoke(formatted_prompt)
    return response.content.strip().lower() == 'yes'
    

def setup_web_scraping_agent():
    """Setup the web scraping agent and related components"""

    # tools
    search_tool = SerperDevTool()  # Tool for performing web searches
    scrape_website = ScrapeWebsiteTool()  # Tool for extracting data from websites

    # agents
    web_search_agent = Agent(
        role = "Expert Web Search Agent",
        goal = "Identify and retrieve relevant web data for user queries",
        backstory = "An expert in identifying valuable web sources for the user's needs",
        allow_delegation=False,
        verbose=True,
        llm=crew_llm  
    )
    
    web_scraper_agent = Agent(
        role = "Expert Web Scraper Agent",
        goal = "Extract and analyze content from specific web pages identified by the search agent",
        backstory="A highly skilled web scraper, capable of analyzing and summarizing website content accurately",
        allow_delegation=False,
        verbose=True,
        llm=crew_llm      
    )

    # tasks
    search_task = Task(
                        description=(
                            "Identify the most relevant web page or article for the topic: '{topic}'. "
                            "Use all available tools to search for and provide a link to a web page "
                            "that contains valuable information about the topic. Keep your response concise."
                        ),
                        expected_output=(
                            "A concise summary of the most relevant web page or article for '{topic}', "
                            "including the link to the source and key points from the content."
                        ),
                        tools=[search_tool],
                        agent=web_search_agent
    )

    scraping_task = Task(
                        description = (
                             "Extract and analyze data from the given web page or website. Focus on the key sections that" 
                             "provide insights into the topic: '{topic}'. Use all available tools to retrieve the content"
                             "and summarize the key findings in a concise manner."     
                        ),
                        expected_output = (
                             "A detailed summary of the content from the given web page or website, highlighting the key insights"
                             "and explaining their relevance to the topic: '{topic}'. Ensure clarity and conciseness."
                        
                        ),
                        tools = [scrape_website],
                        agent = web_scraper_agent    
    )

    crew = Crew(
                agents = [web_search_agent, web_scraper_agent],
                tasks = [search_task, scraping_task],
                verbose = 1,
                memory=False        
    )

    return crew

def get_web_content(query):
    """Get content from web scraping"""
    crew = setup_web_scraping_agent()
    result = crew.kickoff(inputs={"topic": query})
    return result.raw

def setup_vector_db(pdf_path):
    """Setup vector database from PDF"""
    
    # Load and chunk PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 50
    )
    
    chunks = text_splitter.split_documents(documents)
    
    embeddings = OpenAIEmbeddings(
    model = "text-embedding-3-small",   
    api_key = openai_key
    )
    
    vector_db = FAISS.from_documents(chunks, embeddings)

    return vector_db

def get_local_content(vector_db, query):
    """Get content from vector database"""
    docs = vector_db.similarity_search(query, k = 5)
    return " ".join([doc.page_content for doc in docs])


def generate_final_answer(context, query):
    """Generate final answer using LLM"""
    messages = [
                    ("system", "You are a helpful assistant. Use the provided context to answer the query accurately."),
                    ("system", f"Context: {context}"),
                    ("human", query)
               ]
    response = llm.invoke(messages)
    return response.content

def process_query(query, vector_db, local_context):
    """Main function to process user query"""
    # print(f"Processing query: {query}")

    # step 1: check if we can answer from local knowledge
    can_answer_locally = check_local_knowledge(query, local_context)
    # print(f"Can answer locally: {can_answer_locally}")

    # step 2: get context either from local DB or web
    if can_answer_locally:
        context = get_local_content(vector_db, query)
        # print("Retrieved context from local documents")
    else:
        context = get_web_content(query)
        # print("Retrieved context from web scraping")

    # step 3: generate final answer
    answer = generate_final_answer(context, query)
    return answer


# Setup
pdf_path = "Agents4PLC.pdf" 
# print("Setting up vector database...")
vector_db = setup_vector_db(pdf_path)


def agent(query: str): 
    local_context = get_local_content(vector_db, query) 
    result = process_query(query, vector_db, local_context)
    return {"answer":result}
