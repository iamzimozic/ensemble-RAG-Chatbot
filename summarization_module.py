from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_core.runnables import Runnable

class LangChainSummarizer:
    """
    A module for condensing retrieved content into structured summaries 
    using a LangChain LLM object provided during initialization.
    """
    def __init__(self, llm_runnable: Runnable):
        """
        Initializes the summarizer with an already configured LangChain LLM 
        (e.g., an LLM, ChatModel, or a Runnable sequence).
        
        :param llm_runnable: An initialized LangChain object (e.g., a ChatOpenAI 
                             instance or a sequence of runnables) that implements 
                             the invoke or stream methods.
        """
        if not llm_runnable:
            raise ValueError("An initialized LangChain LLM or Runnable object is required.")
        
        self.llm = llm_runnable
        print("LangChain Summarization Module initialized successfully.")
        
        # 1. Define the Prompt Template
        # This template guides the LLM on its summarization task, ensuring 
        # it maintains context and adheres to length constraints.
        self.summary_template = """
        You are an expert summarization bot. Your goal is to condense the provided text 
        into a concise, structured summary.

        Constraints:
        1. The summary must be between {min_length} and {max_length} words long.
        2. Focus on the main facts, arguments, and conclusions.
        3. Maintain the context and tone of the original text.
        4. Present the summary as a flowing paragraph, unless instructed otherwise.
        5. Style preference: {length}

        TEXT TO SUMMARIZE:
        ---
        {text}
        ---

        CONCISE SUMMARY:
        """
        
        self.prompt = PromptTemplate(
            input_variables=["text", "min_length", "max_length", "length"],
            template=self.summary_template
        )
        
        # 2. Define the LangChain executable (using the old LLMChain for simplicity or LCEL)
        # Using LCEL (LangChain Expression Language) for a modern approach:
        self.summary_chain = self.prompt | self.llm
        
    def summarize(self, text: str, min_length: int = 40, max_length: int = 150, length: str = "medium") -> str:
        """
        Generates an abstractive summary of the input text using the configured LLM.
        
        :param text: The raw text content to be summarized.
        :param min_length: The minimum word length constraint for the summary.
        :param max_length: The maximum word length constraint for the summary.
        :return: The generated summary string.
        """
        if not text:
            return "Error: No text provided for summarization."
            
        # Invoke the chain with the structured input variables
        try:
            # Prepare inputs for the prompt template
            input_data = {
                "text": text,
                "min_length": min_length,
                "max_length": max_length,
                "length": length,
            }
            
            # Run the chain
            summary_result = self.summary_chain.invoke(input_data)
            
            # The result object from an LLM can vary, often needing .content 
            # or a simple string coercion depending on the LLM type.
            if hasattr(summary_result, 'content'):
                return summary_result.content.strip()
            return str(summary_result).strip()
            
        except Exception as e:
            return f"Error during summarization execution: {e}"


# Example Usage and Testing (Requires LangChain and an LLM integration like OpenAI)
if __name__ == '__main___':
    # --- IMPORTANT SETUP ---
    # 1. Install necessary libraries: 
    #    pip install langchain-core langchain-openai 
    # 2. Set your API Key: 
    #    import os
    #    os.environ["OPENAI_API_KEY"] = "YOUR_API_KEY"
    
    # NOTE: We use ChatOpenAI as a placeholder for the LLM you will provide.
    from langchain_google_genai import ChatGoogleGenerativeAI
    
    from dotenv import load_dotenv
    import os

    load_dotenv()
    
    GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')

    # Initialize the LLM (This is the step you said you will do in the pipeline)
    try:
        llm_model = ChatGoogleGenerativeAI(model="gemini-2.5-flash",api_key= GOOGLE_API_KEY, temperature=0.1)
        
        # Initialize the LangChain Summarizer with the LLM
        summarizer = LangChainSummarizer(llm_runnable=llm_model)

        # Sample text retrieved from a Knowledge Base or search query
        sample_text = (
            "The Amazon rainforest is the largest rainforest in the world, covering over 5.5 million square "
            "kilometers across nine countries, primarily Brazil (60% of the forest). It is home to a vast "
            "array of biodiversity, including millions of species of insects, plants, and animals. "
            "Scientists estimate that over half of the world's remaining tropical forests are in the Amazon. "
            "Crucially, the forest plays a vital role in regulating the global climate by absorbing "
            "vast amounts of carbon dioxide. Deforestation, driven mainly by cattle ranching and "
            "agriculture, remains a major threat to this irreplaceable ecosystem."
        )

        print("\n--- Raw Input Text ---")
        print(sample_text)

        # Generate the summary
        final_summary = summarizer.summarize(
            text=sample_text, 
            min_length=50, 
            max_length=100,
            length="short"
        )

        print("\n--- Generated Summary ---")
        print(final_summary)
        print("-------------------------")

    except ImportError:
        print("\n*** SETUP WARNING ***")
        print("LangChain or LLM libraries not installed. Skipping live test.")
        print("Please ensure you have 'langchain-core' and your chosen LLM integration (e.g., 'langchain-openai') installed.")
    except Exception as e:
        print(f"\n*** EXECUTION ERROR (Check API Key) ***")
        print(f"Failed to run LLM: {e}")