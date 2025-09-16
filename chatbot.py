import chromadb
from sentence_transformers import SentenceTransformer
import requests
import json
import re
import os
import sys
import argparse
from datetime import datetime
from typing import List, Dict, Optional
import threading
import time


class OVGURAGChatbot:
    def __init__(self, db_dir="chroma_db", model_name="all-MiniLM-L6-v2", openrouter_api_key= "AIzaSyCJyDuuB33WNQpvojd5qJtn5A2coK5B3_E", debug=False):
        """Initialize the OVGU RAG chatbot with OpenRouter R1"""
        self.debug = debug
        print("🤖 Initializing OVGU RAG Chatbot...")

        # Configure OpenRouter API with faster model
        if openrouter_api_key:
            self.api_key = openrouter_api_key
        else:
            self.api_key = os.getenv('OPENROUTER_API_KEY')
            if not self.api_key:
                print("❌ Error: OpenRouter API key not provided!")
                print("Set it as environment variable: export OPENROUTER_API_KEY='your_key_here'")
                sys.exit(1)

        # Use faster model instead of R1 for better response times
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
        self.model_name = "google/gemini-2.5-flash-preview-05-20"
        #self.model_name = "meta-llama/llama-3.3-8b-instruct:free"  # Fast and free!
        # Alternative fast models you can try:
        # self.model_name = "openai/gpt-3.5-turbo"
        # self.model_name = "anthropic/claude-3-haiku"

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://ovgu-chatbot.local",
            "X-Title": "OVGU University Chatbot"
        }

        # Reduce initialization time by skipping API test in normal mode
        if self.debug:
            try:
                self._test_api_connection()
                print("✅ API connection verified")
            except Exception as e:
                print(f"❌ Error connecting to OpenRouter: {e}")
                sys.exit(1)

        # Check database
        if not os.path.exists(db_dir):
            print(f"❌ Error: Database directory '{db_dir}' does not exist.")
            sys.exit(1)

        # Load embedding model (consider caching this)
        print("📖 Loading models...")
        try:
            self.embedding_model = SentenceTransformer(model_name)
            self.chroma_client = chromadb.PersistentClient(path=db_dir)
            self.collection = self.chroma_client.get_collection(name="ovgu_docs")
            doc_count = self.collection.count()
            print(f"✅ Ready! Database has {doc_count} documents")
        except Exception as e:
            print(f"❌ Error initializing: {e}")
            sys.exit(1)

    def _test_api_connection(self):
        """Quick API test"""
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 5
        }
        response = requests.post(self.api_url, headers=self.headers, json=payload, timeout=10)
        if response.status_code != 200:
            raise Exception(f"API test failed: {response.status_code}")

    def search_documents(self, query: str, n_results: int = 3) -> Optional[Dict]:
        """Faster document search with fewer results"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,  # Reduced from 5 to 3 for speed
                include=['documents', 'metadatas', 'distances']
            )
            return results
        except Exception as e:
            if self.debug:
                print(f"Search error: {e}")
            return None

    def format_context(self, search_results: Dict, max_context_length: int = 1500) -> str:
        """Faster, more concise context formatting"""
        try:
            if not search_results or not search_results.get('documents'):
                return ""

            documents = search_results['documents'][0]
            metadatas = search_results.get('metadatas', [[]])[0]
            distances = search_results.get('distances', [[]])[0]

            context_parts = []
            total_length = 0

            for i, doc in enumerate(documents):
                # Skip irrelevant documents faster
                distance = distances[i] if i < len(distances) else 1.0
                if distance > 1.2:  # Stricter relevance threshold
                    continue

                # Quick text cleaning
                text = re.sub(r'\s+', ' ', str(doc)[:800]).strip()  # Shorter excerpts
                if len(text) < 20:
                    continue

                # Simple context format
                metadata = metadatas[i] if i < len(metadatas) else {}
                source = metadata.get('url', 'OVGU')

                context_entry = f"From {source}: {text}\n\n"

                if total_length + len(context_entry) > max_context_length:
                    break

                context_parts.append(context_entry)
                total_length += len(context_entry)

            return "".join(context_parts)
        except Exception as e:
            if self.debug:
                print(f"Context formatting error: {e}")
            return ""

    def create_human_prompt(self, user_query: str, context: str) -> List[Dict]:
        """Create more conversational, human-like prompts"""

        # More natural system message
        system_msg = """You're a friendly OVGU student assistant. Be conversational, helpful, and concise. 
Use a warm, approachable tone like you're chatting with a friend. Keep responses focused and not too formal.
If you don't have complete info, just say so naturally and suggest next steps."""

        if context and context.strip():
            user_content = f"""Here's what I found about OVGU:

{context.strip()}

Question: {user_query}

Please give me a helpful answer based on this info!"""
        else:
            user_content = f"""I'm looking for info about OVGU: {user_query}

I don't have specific details in my database about this, but I can give you general guidance and suggest where to find more info."""

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content}
        ]

    def get_response(self, user_query: str) -> str:
        """Faster response generation with streaming-like feel"""

        # Show immediate feedback
        print("🔍 Searching...", end="", flush=True)

        # Quick search
        search_results = self.search_documents(user_query, n_results=3)
        print(" ✓", end="", flush=True)

        # Quick context
        context = self.format_context(search_results) if search_results else ""
        print(" 🧠 Thinking...", end="", flush=True)

        # Generate response with optimized parameters
        messages = self.create_human_prompt(user_query, context)

        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": 400,  # Shorter for faster responses
            "temperature": 0.7,  # More creative/human-like
            "top_p": 0.95,
            "presence_penalty": 0.1,  # Reduce repetition
            "frequency_penalty": 0.1
        }

        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=30  # Shorter timeout
            )

            print(" ✓\n")  # Clear the progress indicators

            if response.status_code == 200:
                data = response.json()
                if 'choices' in data and data['choices']:
                    content = data['choices'][0]['message']['content']
                    # Post-process for more natural feel
                    return self._humanize_response(content)
                else:
                    return self._get_quick_fallback(user_query)
            else:
                if self.debug:
                    print(f"API Error {response.status_code}: {response.text}")
                return self._get_quick_fallback(user_query)

        except Exception as e:
            print(" ❌")
            if self.debug:
                print(f"Error: {e}")
            return self._get_quick_fallback(user_query)

    def _humanize_response(self, response: str) -> str:
        """Make responses feel more natural and conversational"""
        # Remove overly formal phrases
        response = re.sub(r'^(Based on the information provided[,:]?\s*)', '', response)
        response = re.sub(r'^(According to the information[,:]?\s*)', '', response)
        response = re.sub(r'^(The information indicates that\s*)', '', response)

        # Add conversational starters for some responses
        if len(response) > 100 and not response.startswith(('Hey', 'Hi', 'Sure', 'Great', 'Absolutely')):
            starters = ['Sure!', 'Great question!', 'Absolutely!', 'Here\'s what I can tell you:']
            import random
            if random.random() < 0.3:  # 30% chance to add starter
                response = f"{random.choice(starters)} {response}"

        return response.strip()

    def _get_quick_fallback(self, user_query: str) -> str:
        """Quick, friendly fallback response"""
        return f"""Hey! I'm having a quick technical hiccup, but I can still help! 

For questions about "{user_query}", your best bet is:
• Check out ovgu.de/en/ for official info
• Email international.office@ovgu.de for international student stuff
• Call +49 391 67-01 for general questions

OVGU is an awesome research university in Magdeburg with great programs in engineering, sciences, medicine, and more. Lots of English programs too!

Try asking again in a moment! 😊"""

    def interactive_mode(self):
        """Improved interactive experience"""
        print("\n" + "🎓" * 30)
        print("Hey there! I'm your OVGU assistant! 🤖")
        print("Ask me anything about Otto von Guericke University.")
        print("Type 'quit' to exit or 'test' for diagnostics.")
        print("🎓" * 30 + "\n")

        while True:
            try:
                user_query = input("💬 You: ").strip()

                if user_query.lower() in ['quit', 'exit', 'bye', 'q']:
                    print("👋 Thanks for chatting! Have a great day!")
                    break

                if user_query.lower() == 'test':
                    self.test_basic_functionality()
                    continue

                if not user_query:
                    continue

                print("🤖 OVGU Bot: ", end="")

                # Time the response for debugging
                start_time = time.time()
                response = self.get_response(user_query)
                end_time = time.time()

                print(response)

                if self.debug:
                    print(f"\n⏱️ Response time: {end_time - start_time:.1f}s")

                print("\n" + "─" * 50 + "\n")

            except KeyboardInterrupt:
                print("\n👋 Bye!")
                break
            except Exception as e:
                print(f"\n❌ Oops! Something went wrong: {e}")

    def test_basic_functionality(self):
        """Quick functionality test"""
        print("\n🧪 Running quick tests...")

        try:
            # Test search
            results = self.search_documents("university", n_results=2)
            if results and results.get('documents'):
                print("✅ Database search: OK")
            else:
                print("❌ Database search: Failed")
                return

            # Test API
            test_payload = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 10
            }

            response = requests.post(self.api_url, headers=self.headers, json=test_payload, timeout=10)
            if response.status_code == 200:
                print("✅ API connection: OK")
            else:
                print(f"❌ API connection: Failed ({response.status_code})")

            print("✅ All systems go! 🚀")

        except Exception as e:
            print(f"❌ Test failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="OVGU RAG Chatbot - Now faster & friendlier!")
    parser.add_argument("--query", "-q", type=str, help="Ask a single question")
    parser.add_argument("--api-key", type=str, help="OpenRouter API key")
    parser.add_argument("--db-dir", default="chroma_db", help="Database directory")
    parser.add_argument("--debug", action="store_true", help="Debug mode")

    args = parser.parse_args()

    try:
        chatbot = OVGURAGChatbot(
            db_dir=args.db_dir,
            openrouter_api_key=args.api_key,
            debug=args.debug
        )

        if args.query:
            print(f"Question: {args.query}")
            print("─" * 40)
            response = chatbot.get_response(args.query)
            print(response)
        else:
            chatbot.interactive_mode()

    except Exception as e:
        print(f"❌ Startup error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()