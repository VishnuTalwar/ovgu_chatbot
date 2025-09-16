import json
import os
import shutil
from tqdm import tqdm
import chromadb
from sentence_transformers import SentenceTransformer


def create_ovgu_database():
    """Create OVGU database with forced persistence"""

    print("🚀 Creating OVGU Database with Reliable Persistence")
    print("=" * 60)

    # Configuration
    JSONL_FILE = "ovgu_content.jsonl"
    DB_DIR = "chroma_db"
    COLLECTION_NAME = "ovgu_docs"
    BATCH_SIZE = 20  # Smaller batches for reliability

    # Check if JSONL file exists
    if not os.path.exists(JSONL_FILE):
        print(f"❌ Error: {JSONL_FILE} not found!")
        return False

    # Remove old database if it exists
    if os.path.exists(DB_DIR):
        print(f"🗑️ Removing existing database directory: {DB_DIR}")
        shutil.rmtree(DB_DIR)

    try:
        # Load embedding model
        print("📖 Loading embedding model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")

        # Create ChromaDB client with explicit settings
        print("🗄️ Creating ChromaDB client...")
        client = chromadb.PersistentClient(path=DB_DIR)

        # Create collection
        print("📁 Creating collection...")
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"description": "OVGU University information database"}
        )

        # Read and count documents first
        print("📊 Counting documents...")
        with open(JSONL_FILE, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        valid_docs = 0
        for line in lines:
            try:
                obj = json.loads(line)
                content = obj.get("content", "")
                if isinstance(content, list):
                    text = " ".join(content)
                else:
                    text = str(content)
                if text.strip():
                    valid_docs += 1
            except:
                continue

        print(f"📈 Found {valid_docs} valid documents to process")

        # Process documents in batches
        doc_count = 0
        batch_texts = []
        batch_ids = []
        batch_metadatas = []

        print("🔄 Processing documents...")

        for line_num, line in enumerate(tqdm(lines, desc="Processing documents")):
            try:
                obj = json.loads(line)
                content = obj.get("content", "")

                # Convert content to text
                if isinstance(content, list):
                    text = " ".join(content)
                else:
                    text = str(content)

                # Skip empty content
                if not text.strip():
                    continue

                # Prepare document
                doc_id = f"doc_{doc_count}"
                metadata = {
                    "url": obj.get("url", ""),
                    "type": obj.get("type", "html"),
                    "source": "ovgu_extraction"
                }

                batch_texts.append(text)
                batch_ids.append(doc_id)
                batch_metadatas.append(metadata)
                doc_count += 1

                # Process batch when it's full
                if len(batch_texts) >= BATCH_SIZE:
                    success = process_batch(model, collection, batch_texts, batch_ids, batch_metadatas)
                    if not success:
                        print(f"⚠️ Failed to process batch starting at document {doc_count - len(batch_texts)}")

                    # Clear batch
                    batch_texts = []
                    batch_ids = []
                    batch_metadatas = []

            except json.JSONDecodeError:
                print(f"⚠️ Invalid JSON on line {line_num + 1}")
                continue
            except Exception as e:
                print(f"⚠️ Error processing line {line_num + 1}: {e}")
                continue

        # Process remaining documents
        if batch_texts:
            success = process_batch(model, collection, batch_texts, batch_ids, batch_metadatas)
            if not success:
                print(f"⚠️ Failed to process final batch")

        # Verify collection
        final_count = collection.count()
        print(f"\n✅ Database creation completed!")
        print(f"📊 Total documents in collection: {final_count}")
        print(f"💾 Database location: {os.path.abspath(DB_DIR)}")

        # Test query
        if final_count > 0:
            print("\n🔍 Testing database with sample query...")
            test_query(collection, model)
        else:
            print("❌ No documents were added to the collection!")
            return False

        # Force persistence by recreating client connection
        print("💾 Ensuring data persistence...")
        client = chromadb.PersistentClient(path=DB_DIR)
        collections = client.list_collections()

        if any(c.name == COLLECTION_NAME for c in collections):
            test_collection = client.get_collection(COLLECTION_NAME)
            persistent_count = test_collection.count()
            print(f"✅ Persistence verified: {persistent_count} documents")
            return persistent_count > 0
        else:
            print("❌ Collection not found after persistence check!")
            return False

    except Exception as e:
        print(f"❌ Error creating database: {e}")
        import traceback
        traceback.print_exc()
        return False


def process_batch(model, collection, texts, ids, metadatas):
    """Process a batch of documents"""
    try:
        # Create embeddings
        embeddings = model.encode(texts, show_progress_bar=False)

        # Add to collection
        collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings.tolist()
        )

        return True

    except Exception as e:
        print(f"❌ Batch processing error: {e}")
        return False


def test_query(collection, model):
    """Test the collection with a sample query"""
    try:
        test_queries = ["university information", "international students", "admission requirements"]

        for query in test_queries:
            results = collection.query(
                query_texts=[query],
                n_results=2
            )

            if results and results.get('documents') and results['documents'][0]:
                print(f"✅ Query '{query}' found {len(results['documents'][0])} results")
                # Show first result preview
                first_doc = results['documents'][0][0]
                first_url = results['metadatas'][0][0].get('url', 'No URL')
                print(f"   📄 Sample result: {first_doc[:100]}...")
                print(f"   🔗 URL: {first_url}")
                break
        else:
            print("⚠️ No results found for test queries")

    except Exception as e:
        print(f"❌ Query test failed: {e}")


def verify_database():
    """Verify the database exists and works"""
    print("\n🔍 Verifying Database")
    print("=" * 30)

    DB_DIR = "chroma_db"
    COLLECTION_NAME = "ovgu_docs"

    if not os.path.exists(DB_DIR):
        print(f"❌ Database directory {DB_DIR} does not exist")
        return False

    try:
        # Test connection
        client = chromadb.PersistentClient(path=DB_DIR)
        collections = client.list_collections()

        print(f"📚 Found {len(collections)} collections:")
        for collection in collections:
            print(f"   - {collection.name}: {collection.count()} documents")

        # Test specific collection
        if any(c.name == COLLECTION_NAME for c in collections):
            collection = client.get_collection(COLLECTION_NAME)
            count = collection.count()
            print(f"✅ {COLLECTION_NAME} collection verified with {count} documents")
            return count > 0
        else:
            print(f"❌ {COLLECTION_NAME} collection not found")
            return False

    except Exception as e:
        print(f"❌ Database verification failed: {e}")
        return False


if __name__ == "__main__":
    print("🤖 OVGU Database Creator")
    print("=" * 60)

    # Create database
    success = create_ovgu_database()

    if success:
        print("\n" + "=" * 60)
        print("🎉 SUCCESS! Database created successfully!")
        print("=" * 60)
        print("You can now run your chatbot:")
        print("   python chatbot.py")
        print("=" * 60)

        # Final verification
        verify_database()

    else:
        print("\n" + "=" * 60)
        print("❌ FAILED! Database creation failed!")
        print("=" * 60)
        print("Please check the error messages above.")
        print("Common solutions:")
        print("1. Check if ovgu_content.jsonl has valid data")
        print("2. Install required packages: pip install chromadb sentence-transformers")
        print("3. Check disk space and file permissions")