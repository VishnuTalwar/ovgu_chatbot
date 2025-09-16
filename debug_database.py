import chromadb
from chromadb.config import Settings
import os
import json


def check_everything():
    print("🔍 OVGU Database Diagnostic")
    print("=" * 50)

    # 1. Check files
    print("📁 File Check:")
    files_to_check = ["ovgu_content.jsonl", "chroma_db"]
    for file in files_to_check:
        exists = os.path.exists(file)
        print(f"   {file}: {'✅ EXISTS' if exists else '❌ MISSING'}")

        if file == "ovgu_content.jsonl" and exists:
            try:
                with open(file, 'r') as f:
                    lines = f.readlines()
                print(f"      📊 Lines in file: {len(lines)}")

                # Check first line
                if lines:
                    try:
                        first_entry = json.loads(lines[0])
                        print(f"      ✅ First entry valid JSON")
                        print(f"      📝 URL: {first_entry.get('url', 'No URL')}")
                    except:
                        print(f"      ❌ First line invalid JSON")
            except Exception as e:
                print(f"      ❌ Error reading file: {e}")

    print("\n" + "=" * 50)

    # 2. Check ChromaDB
    print("🗄️ ChromaDB Check:")
    try:
        client = chromadb.Client(Settings(
            persist_directory="chroma_db",
            anonymized_telemetry=False
        ))
        print("   ✅ ChromaDB client created")

        # List all collections
        collections = client.list_collections()
        print(f"   📚 Collections found: {len(collections)}")

        if collections:
            for collection in collections:
                print(f"      - {collection.name} ({collection.count()} docs)")
        else:
            print("      ❌ No collections found!")

        # Try to create collection manually
        try:
            test_collection = client.create_collection("test_collection")
            print("   ✅ Can create collections")
            client.delete_collection("test_collection")
            print("   ✅ Can delete collections")
        except Exception as e:
            print(f"   ❌ Cannot create collections: {e}")

    except Exception as e:
        print(f"   ❌ ChromaDB error: {e}")

    print("\n" + "=" * 50)

    # 3. Try to manually create ovgu_docs collection
    print("🛠️ Manual Collection Creation:")
    try:
        client = chromadb.Client(Settings(
            persist_directory="chroma_db",
            anonymized_telemetry=False
        ))

        # Delete if exists
        try:
            client.delete_collection("ovgu_docs")
            print("   🗑️ Deleted existing ovgu_docs")
        except:
            pass

        # Create new
        collection = client.create_collection("ovgu_docs")
        print("   ✅ Created ovgu_docs collection")

        # Verify
        collections = client.list_collections()
        ovgu_exists = any(c.name == "ovgu_docs" for c in collections)
        print(f"   ✅ Verification: ovgu_docs exists = {ovgu_exists}")

        return True

    except Exception as e:
        print(f"   ❌ Error creating collection: {e}")
        return False


def manual_add_documents():
    """Manually add a few documents to test"""
    print("\n🔬 Manual Document Test:")

    if not os.path.exists("ovgu_content.jsonl"):
        print("   ❌ No JSONL file to read from")
        return False

    try:
        from sentence_transformers import SentenceTransformer

        # Load model
        print("   📖 Loading embedding model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")

        # Connect to database
        client = chromadb.Client(Settings(
            persist_directory="chroma_db",
            anonymized_telemetry=False
        ))

        collection = client.get_collection("ovgu_docs")

        # Read a few lines from JSONL
        with open("ovgu_content.jsonl", 'r') as f:
            lines = f.readlines()[:3]  # Just first 3 lines

        docs_added = 0
        for i, line in enumerate(lines):
            try:
                obj = json.loads(line)
                text = " ".join(obj["content"]) if isinstance(obj["content"], list) else str(obj["content"])

                if text.strip():
                    # Create embedding
                    embedding = model.encode(text).tolist()

                    # Add to collection
                    collection.add(
                        documents=[text],
                        metadatas=[{"url": obj["url"]}],
                        ids=[f"test_doc_{i}"],
                        embeddings=[embedding]
                    )
                    docs_added += 1

            except Exception as e:
                print(f"   ⚠️ Error processing line {i}: {e}")

        print(f"   ✅ Added {docs_added} test documents")
        print(f"   📊 Total documents in collection: {collection.count()}")

        return True

    except Exception as e:
        print(f"   ❌ Error in manual test: {e}")
        return False


def test_chatbot():
    """Test if chatbot can now work"""
    print("\n🤖 Chatbot Test:")

    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        client = chromadb.Client(Settings(
            persist_directory="chroma_db",
            anonymized_telemetry=False
        ))

        collection = client.get_collection("ovgu_docs")
        print(f"   ✅ Connected to ovgu_docs ({collection.count()} docs)")

        # Test query
        if collection.count() > 0:
            query_embedding = model.encode("university information").tolist()
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=1
            )

            if results and results['documents'][0]:
                print("   ✅ Query test successful!")
                print(f"   📄 Found result: {results['documents'][0][0][:100]}...")
            else:
                print("   ⚠️ Query returned no results")
        else:
            print("   ⚠️ Collection is empty")

        return True

    except Exception as e:
        print(f"   ❌ Chatbot test failed: {e}")
        return False


if __name__ == "__main__":
    print("Starting comprehensive diagnostic...\n")

    # Step 1: Check current state
    check_everything()

    # Step 2: Try manual fix
    success = manual_add_documents()

    # Step 3: Test chatbot
    if success:
        test_chatbot()
        print("\n🎉 If everything looks good above, try running your chatbot now!")
    else:
        print("\n❌ Issues found. Please check the errors above.")
        print("\nPossible solutions:")
        print("1. Make sure ovgu_content.jsonl has valid content")
        print("2. Delete chroma_db directory and run main.py again")
        print("3. Check if you have the required packages installed")