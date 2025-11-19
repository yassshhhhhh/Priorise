import streamlit as st
import pandas as pd
from pandasai import SmartDataframe
from pandasai import SmartDatalake
from pandasai.llm import OpenAI
import os
from dotenv import load_dotenv
import openpyxl
from openpyxl import Workbook
from pandasai.helpers.openai_info import get_openai_callback
import time
import os
from openai import OpenAI as OpenAIClient
from pandasai.connectors import PandasConnector
import ast
from pptx import Presentation
import json
from datetime import datetime
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pdf2image import convert_from_path
import fitz  # PyMuPDF
import io
from PIL import Image
import tempfile
from pptx.enum.shapes import MSO_SHAPE_TYPE
import base64
from io import BytesIO
import numpy as np
import cv2
import shutil  # For directory cleanup
from utils import data_dictt, FAQs, mark_D, dril_ppt, drill_p_m, consolidation_prompt, consolidatin_prompt_main
from database import DocumentDatabase
import hashlib

# Imports from filtered.py
from temp_filtered import * 
from infographic_functions import *
# -----------------------
# At top of app.py (right after imports)
for key, val in {
    "chat_history": [],
    "should_run_filtered": False,
    "should_show_selection": True,
    "last_query": None,
    "filtered_results": None,   # whatever filtered.py returns
    "selected_prompts": None,   # user's filtered selection
    "filtered_answers": None,   # answered filtered queries
    "show_unfiltered": False,
    "final_answer": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val


UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)
# -----------------------

# Keep only these lines after import
st.cache_data.clear()
st.cache_resource.clear()
st.session_state.should_query = False
load_dotenv()

# Initialize database
db = DocumentDatabase()

# Initialize session state for storing prompts and feedback
if "previous_prompts" not in st.session_state:
    st.session_state.previous_prompts = []
if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []
if "should_query" not in st.session_state:
    st.session_state.should_query = False
if "use_tesseract" not in st.session_state:
    st.session_state.use_tesseract = False
if "debug_mode" not in st.session_state:
    st.session_state.debug_mode = False
if "current_query" not in st.session_state:
    st.session_state.current_query = None
# Recently Updated.
if 'triangulation' not in st.session_state:
    st.session_state['triangulation'] = None
if 'main_answer_df' not in st.session_state:
    st.session_state['main_answer_df'] = None
if 'main_answer_des' not in st.session_state:
    st.session_state['main_answer_des'] = None
if "database_previous_prompts" not in st.session_state:
    st.session_state.database_previous_prompts = []
if "last_generated_sql" not in st.session_state:
    st.session_state['last_generated_sql'] = ''
if "query_sql_map" not in st.session_state:
    st.session_state['query_sql_map'] = {}
if "selected_sql_for_edit" not in st.session_state:
    st.session_state['selected_sql_for_edit'] = ''
# if "current_query_token_usage" not in st.session_state:
#     st.session_state.current_query_token_usage = 0
# token_usage_placeholder = st.empty()

if "specific_imply" not in st.session_state:
    st.session_state['specific_imply'] = None

def add_token_usage(token_count: int, query_text: str, usage_type: str = "LLM Query"):
    if "current_query_token_usage" not in st.session_state:
        st.session_state.current_query_token_usage = 0
    if "token_usage_history" not in st.session_state:
        st.session_state.token_usage_history = []

    st.session_state.current_query_token_usage += token_count
    st.session_state.token_usage_history.append({
        "query": query_text,
        "tokens": token_count,
        "type": usage_type
    })

token_placeholder = st.empty()

def display_token_usage():
    token_count = st.session_state.get("current_query_token_usage", 0)
    token_placeholder.markdown(
        f"""
        <div style="
            position: fixed;
            bottom: 10px;
            right: 10px;
            background-color: #f1f1f1;
            padding: 8px 12px;
            border-radius: 8px;
            box-shadow: 0 0 8px rgba(0,0,0,0.1);
            font-size: 14px;
            color: #333;
            z-index: 1000;
        ">
            Total tokens used: <b>{token_count}</b>
        </div>
        """, unsafe_allow_html=True
    )

# Call this once per run, after token updates (or at end of main script)
# display_token_usage()

# Function for Dataframe format:
def format_number_in_df(x, is_year=False):
            if pd.isna(x):
                return ""
            
            if is_year:
                return f"{int(x)}"
            
            # If it's effectively an integer (e.g., 2023.0), show without decimals
            if isinstance(x, (int, float)):
                if float(x).is_integer():
                    return f"{int(x)}"
                else:
                    return f"{x:,.2f}"
            
            return x  # For non-numeric types
        
def format_df(df:pd.DataFrame):
    df = df.reset_index(drop=True)

    for col in df.columns:
        if col.strip().lower() == "year":
            df[col] = df[col].map(lambda x: format_number_in_df(x, is_year=True))
        elif pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(format_number_in_df)

    return df

# Initialize lists for storing processed documents
pdf_texts = []
ppt_texts = []
dataframes = []
extracted_images = []

unique_values_dict = {}
data_dict = data_dictt

# Define FAQs categorized by function
frequently_asked_prompts_by_function = FAQs

# Page title
st.title("Priorise Insights Engine")

def calculate_file_hash(file_content):
    """Calculate SHA-256 hash of file content"""
    return hashlib.sha256(file_content).hexdigest()

# Add custom CSS to hide file uploader size limit text
st.markdown(mark_D, unsafe_allow_html=True)
# Near the top of your file, after the title
tab1, tab2, tab3 = st.tabs(["Main", "SQL", "Chat History"])

# Initialize OpenAI client
# llm = OpenAI(api_token=os.getenv("OPEN_API_KEY"), temperature=0, seed=42, model="gpt-4o")
# client = OpenAIClient(api_key=os.getenv("OPEN_API_KEY"))

# ----------------------------------------------------------------------------------------------
# Here Writing Engine
from temp_filtered import QueryProcessor, KPISelector, SmartQueryEngine, schema_json, kpi_dict
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# y_processor = QueryProcessor(openai_api_key=os.getenv("OPENAI_API_KEY"))
kpi_selector = KPISelector()
DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "database": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "port": os.getenv("DB_PORT")
    }

if 'engine' not in st.session_state:
    st.session_state.engine = SmartQueryEngine(
        client=client,
        schema_json=schema_json,
        db_config=DB_CONFIG,
        kpi_dict=kpi_dict
    )

if 'query_processor' not in st.session_state:
    st.session_state.query_processor = QueryProcessor(openai_api_key=os.getenv("OPENAI_API_KEY"))
# -----------------------------------------------------------------------------------------------

# Add after imports
if st.session_state.debug_mode:
    def check_poppler_installation():
        try:
            # Check if poppler is in PATH
            paths = os.environ["PATH"].split(os.pathsep)
            st.write("Checking PATH for Poppler:")
            poppler_found = False
            for path in paths:
                if "poppler" in path.lower():
                    st.write(f"Found Poppler in PATH: {path}")
                    poppler_found = True
            
            if not poppler_found:
                st.warning("Poppler not found in PATH")
            
            # Try to execute pdftoppm (a Poppler utility)
            import subprocess
            try:
                subprocess.run(['pdftoppm', '-v'], capture_output=True)
                st.success("Poppler utilities are accessible!")
            except FileNotFoundError:
                st.error("Poppler utilities not found in system PATH")
        except Exception as e:
            st.error(f"Error checking Poppler installation: {str(e)}")
    
    # Add a debug section in the sidebar
    with st.sidebar:
        with st.expander("Debug Poppler Installation"):
            check_poppler_installation()

# Updated this for Vector database implementation
import chromadb
from pdf_images import extract_charts_with_titles_from_pdf, ask_gpt4o
import tiktoken

CHROMA_PATH =r"C:\Users\Yashraj\Desktop\Streamlit\testing-chromaDB"
EMBED_MODEL = "text-embedding-ada-002"  # Or any compatible OpenAI embedding model
encoding = tiktoken.encoding_for_model(EMBED_MODEL)

# -------------- Initialization --------------
croma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection_name = "testmetadata"

try:
    collection = croma_client.get_collection(collection_name)
    # print(collection.get())
except:
    # collection = croma_client.create_collection(collection_name)
    st.warning(f"NO collections found with the name {collection_name}.")
    print(f"NO collections found with the name {collection_name}.")

# In tab1 (Main), put all your existing main content
with tab1:
    # Sidebar content
    with st.sidebar:
        st.image("Logo.jpg", width=280)
        # selected_function = st.selectbox("Choose a function", list(frequently_asked_prompts_by_function.keys()))
        # with st.expander("Frequently Asked Prompts"):
        #     st.write(f"Here are some frequently asked questions for the {selected_function} function:")
        #     for i, prompt in enumerate(frequently_asked_prompts_by_function[selected_function], 1):
        #         st.write(f"{i}. {prompt}")
        # st.subheader("Upload Your Datasets")

        smart_engine = st.session_state.engine
        table_names = smart_engine.fetch_table_names()

        # Sidebar for table selection
        selected_table = st.sidebar.selectbox("Select a Table", table_names)
        if selected_table:
            # Expander for schema or columns
            with st.sidebar.expander(f"Columns for '{selected_table}'"):
                column_names = smart_engine.fetch_column_names(selected_table)
                # schema_description = smart_engine.fetch_table_schema(selected_table)
            
                for name in column_names:
                    st.markdown(name)
                
                # st.subheader("Schema Description")
                # st.text(schema_description)

        uploaded_pdfs = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
        file_hash = None
        file_already_embedded = False

        if uploaded_pdfs:
            for uploaded_pdf in uploaded_pdfs:
                st.markdown(f"### Processing: `{uploaded_pdf.name}`")

                # Read and hash
                file_bytes = uploaded_pdf.read()
                file_hash = hashlib.sha256(file_bytes).hexdigest()
                print(file_hash)

                # Check for existing in ChromaDB
                existing = collection.get(where={"file_hash": file_hash})
                if existing and existing["ids"]:
                    st.info(f"🔁 `{uploaded_pdf.name}` already processed. Skipping embedding.")
                    continue  # Skip to next file
                else:
                    print("no hashfile has found")
                print(existing)
                # Save to temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(file_bytes)
                    pdf_path = tmp.name

                st.success(f"🆕 `{uploaded_pdf.name}` is new. Starting embedding...")

                
                metadata = extract_charts_with_titles_from_pdf(pdf_path)
                total_tokens_usage = 0

                for page_num, data in metadata.items():
                    text = data['text']
                    charts = data['charts']
                    chart_titles = [chart["title"] for chart in charts if chart["title"]]
                    chart_titles_str = "-*&*-".join(chart_titles) if chart_titles else "(no titles)"
                    image_paths_list = [chart["image"] for chart in charts if chart["image"]]
                    image_paths_str = "-*&*-".join(image_paths_list) if image_paths_list else ""

                    full_context = text+chart_titles_str+image_paths_str
                
                    num_tokens = len(encoding.encode(full_context))
                    total_tokens_usage += num_tokens

                    embedding_response = openai.embeddings.create(input=full_context, model=EMBED_MODEL)
                    embedding = embedding_response.data[0].embedding

                    collection.add(
                    ids=[f"{file_hash}_page_{page_num}"],
                    documents=[text],
                    embeddings=[embedding],
                    metadatas=[
                                {   "page": page_num, 
                                    "chart_titles": chart_titles_str, 
                                    "image_paths": image_paths_str, 
                                    "file_hash": file_hash
                                }])

                add_token_usage(token_count=total_tokens_usage, query_text="Page Wise PDFs Embeddings", usage_type="Vector Embeddings")
                st.success(f"✅ `{uploaded_pdf.name}` embedded successfully! Total tokens: {total_tokens_usage}")


    # Main content
    # st.write("---")
    st.subheader("How can I help you?")
    temp_query = st.text_input("Enter your question:")

    st.toast("Tip: Expand below to add specific implementation details!", icon="💡")
    
    # Expander for optional details
    with st.expander("Add specific implementation (optional)"):
        specific_impl = st.text_input("Implementation details", key="specific_impl")

    # For safety checks
    temp_e = st.session_state.engine

    # Ask button and save query to chat history
    col1, col2, col3, empty_col = st.columns([0.9, 1.6, 1, 1.8])
    with col1:
        if st.button("Sql Query", key="ask_btn"):
            if temp_query:
                st.session_state.current_query_token_usage = 0

                safe_user_query, tok = temp_e.is_natural_language_query_safe(temp_query)
                add_token_usage(tok, "Safety check", "checking for readonly")

                if safe_user_query == "UNSAFE":
                    st.toast("This application only supports **read-only** SQL queries, CRUD operations are not allowed.", icon="⚠️")
                else:
                    safe_specific_implementation = "SAFE"

                    if specific_impl:
                        safe_specific_implementation, spe_tok = temp_e.is_natural_language_query_safe(specific_impl)
                        add_token_usage(spe_tok, "Safety check", "for specific Implemtation")

                    if safe_specific_implementation == "UNSAFE":
                        st.toast("This application  only supports **read-only** SQL queries, CRUD operations are not allowed.", icon="⚠️")
                    else:
                        st.session_state.should_query = True
                        st.session_state['chat_history'].append({"query": temp_query, "response": None})
                        st.session_state.current_query = temp_query  # Store the current query
                        # Updated
                        st.session_state.should_run_filtered = True
                        st.session_state.last_query = temp_query
                        st.session_state['main_answer_df'] = None
                        st.session_state['main_answer_des'] = None
                        st.session_state.database_previous_prompts.append(temp_query)

    with col2:
        if st.button("Query Knowledge Base", key="kb_btn"):
            if temp_query:
                st.session_state.current_query_token_usage = 0
                st.session_state.should_query_kb = True
                st.session_state.current_query = temp_query
    
    with col3:
        if st.button("Triangulation", key="Tri_btn"):
            if temp_query:
                st.session_state.current_query_token_usage = 0
                safe, tok = temp_e.is_natural_language_query_safe(temp_query)
                add_token_usage(tok, "Safety check", "checking for readonly")
                if safe == "UNSAFE":
                    st.toast("CRUD operations are not allowed during triangulation.", icon="⚠️")
                else:
                    safe_spe = "SAFE"
                    if specific_impl:
                        safe_spe, spec_tok = temp_e.is_natural_language_query_safe(specific_impl)
                        print(specific_impl)
                        add_token_usage(spec_tok, "Safety check", "specific implementation")
                    
                    if safe_spe == "UNSAFE":
                        st.toast("CRUD operations are not allowed during triangulation.", icon="⚠️")
                    else:
                        st.session_state.should_query = True
                        st.session_state.current_query = temp_query
                        st.session_state.last_query = temp_query
                        st.session_state.triangulation = True


    if temp_query:
        st.markdown(f"<p style='font-size:20px; font-weight:bold;'>{temp_query}</p>", unsafe_allow_html=True)
    else:
        st.write("No query entered yet.")

    if st.session_state.get('should_query_kb', False):
        st.session_state['main_answer_df'] = None #Setting it to none because is should not display the main answer Dataframe.
        st.session_state['main_answer_des'] = None #Setting it to none because is should not display the main answer Description.
        # ---- Start your inline logic here ----
        kb_query = st.session_state.current_query
        # st.write(f"Querying Knowledge Base for: {kb_query}")
        st.markdown("**Query Knowledge Base:**")
        # Updated this for Vector database implementation

        with st.spinner("Processing query..."):
            query_emb = openai.embeddings.create(input=kb_query, model=EMBED_MODEL)
            query_embedding = query_emb.data[0].embedding

            query_tokens = len(encoding.encode(kb_query))
            # print(query_tokens)
            add_token_usage(query_tokens, 'user query tokens', 'query embeddings')
            print("5")

            query_filter = {}
            # if file_hash:
            #     query_filter["file_hash"] = file_hash
            # if selected_page:
            #     query_filter["page"] = int(selected_page)

            collection = croma_client.get_collection(collection_name)

            try:
                print("6")
                print(collection.get())
                results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=2,
                    # where=query_filter
                )
                print("7")
                documents_list = results["documents"][0]
                metadata_list = results["metadatas"][0]

                if not documents_list or not documents_list[0].strip():
                    st.warning("❌ No relevant data found. Please upload a related PDF.")
                else:
                    page_texts = []
                    chart_titles = []
                    image_paths = []

                    for doc_text, metadata in zip(documents_list, metadata_list):
                        page_texts.append(doc_text)

                        titles_str = metadata.get("chart_titles", "")
                        titles_list = titles_str.split("-*&*-")
                        chart_titles.extend(titles_list)

                        image_str = metadata.get("image_paths", "")
                        image_paths_list = image_str.split("-*&*-")
                        image_paths.extend(image_paths_list)

                    combined_page_text = "\n\n".join(page_texts)

                    answer, total_tokens_gpt = ask_gpt4o(
                        question=kb_query,
                        page_text=combined_page_text,
                        image_paths=image_paths,
                        chart_titles=chart_titles,
                    )

                    add_token_usage(total_tokens_gpt, "GPT Tokens", "For GPT-4o")
                    
                    st.markdown("### ✅ Answer")
                    st.write(answer)

                    with st.expander("📄 Page Content Used"):
                        st.write(combined_page_text)

                    with st.expander("📌 Chart Titles"):
                        st.write(chart_titles)

                    if image_paths:
                        st.markdown("### 🖼️ Chart Images")
                        for img_path in image_paths:
                            st.image(img_path, caption=img_path)

            except Exception as e:
                st.error(f"Error querying vector database: {e}")
        

    # ---- End your inline logic ----
    st.session_state.should_query_kb = False
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#This Part code is for the Triangulation.
    if st.session_state.triangulation:
        syn_dataframe = ""
        syn_insights = ""
        if not uploaded_pdfs:
                st.warning("Please Upload files for Text extraction to process Triangulation analysis!")
        with st.spinner("Triangulation analysis..."):
            y_processor = st.session_state.query_processor
            result = y_processor.process_query(st.session_state.last_query)
            y_intent = result['intent']
            print(y_intent)
            add_token_usage(result['total_tokens'], st.session_state.last_query, usage_type="Intent Classification")

            engine = st.session_state.engine

            if y_intent == 'compare':
                init_sql, tokens_used_for_init_sql = engine.generate_compare_sql(result["original_query"], specific_implementation=st.session_state.specific_impl)
            else:
                init_sql, tokens_used_for_init_sql = engine.generate_simple_sql(result["original_query"], specific_implementation=st.session_state.specific_impl)
            # st.code(init_sql, language="sql")
            add_token_usage(tokens_used_for_init_sql, result["original_query"], usage_type="Initial SQL generation")

            # Validate/fix if desired
            validation_results = engine.validate_queries_with_explain([{"prompt": result["original_query"], "sql": init_sql}])
            print(validation_results)
            if validation_results["failed"]:
                fix_results = engine.fix_failed_queries_with_llm(validation_results["failed"])
                # print(fix_results)
                add_token_usage(fix_results['fixed_results'][0]['token_used'], result["original_query"], usage_type="For Fixing failed queries.")
                print(fix_results['fixed_results'][0]['llm_suggestion'])
                fixed_sql = fix_results['fixed_results'][0]['llm_suggestion']
                cleaned_query = fixed_sql.replace("```sql", "").replace("```", "").replace("\n", "").strip()
                try:
                    result_df = engine.execute_sql(cleaned_query)
                    des_sql, toke = engine.describe_sql(cleaned_query)
                    add_token_usage(toke, "SQL description", "For Description")
                    st.session_state['last_generated_sql'] = cleaned_query
                    st.session_state['query_sql_map'][result["original_query"]] = cleaned_query
                    # st.dataframe(result_df)
                    # For Showing Initial Sql table
                    st.session_state['main_answer_df'] = result_df
                    st.session_state['main_answer_des'] = des_sql
                    print(result_df)
                    print(type(result_df))
                    syn_dataframe = result_df

                except Exception as e:
                    # st.error(f"Failed to execute SQL: {e}")
                    st.write("There's no data related to the question in the database.")
                
            elif validation_results["successful"]:
                try:
                    result_df = engine.execute_sql(init_sql)
                    des_sql, toke = engine.describe_sql(init_sql)
                    add_token_usage(toke, "SQL description", "For Description")
                    st.session_state['last_generated_sql'] = init_sql
                    st.session_state['query_sql_map'][result["original_query"]] = init_sql
                    # st.dataframe(result_df)
                    # For Showing Initial Sql table
                    st.session_state['main_answer_df'] = result_df
                    st.session_state['main_answer_des'] = des_sql
                    # print(result_df.to_string())
                    # print(type(result_df))
                    syn_dataframe = result_df

                except Exception as e:
                    st.write("There's no data related to the question in the database.")

            if y_intent == 'compare' or y_intent == 'analysis':
                st.write('Text Extraction form the PDF')

                # EXCEL_FILE_PATH = "callback_data.xlsx"
                # user_defined_path = os.getcwd()
                # udp = os.path.join(user_defined_path, "exports", "charts")

                # if uploaded_files:
                #     dataframes = []
                #     pdf_texts = []
                #     ppt_texts = []  # New list for PPT data
                #     extracted_images = []
                    
                #     for uploaded_file in uploaded_files:
                #         try:
                #             if uploaded_file.name.endswith('.pptx'):
                #                 # Process PPTX files
                #                 uploaded_file.seek(0)
                #                 pptx_result = test_process_pptx_with_gpt4v(uploaded_file)
                #                 add_token_usage(token_count=pptx_result['total_tokens'], query_text="Processing PPTX", usage_type="Processing PPTX")
                #                 if pptx_result:
                #                     ppt_texts.append({
                #                         "name": uploaded_file.name,
                #                         "text": pptx_result["text"],
                #                         "slides": pptx_result["slides/pages"]
                #                     })
                                
                #                 # Extract images from PPTX
                #                 uploaded_file.seek(0)
                #                 pptx_images = test_extract_images_from_pptx(uploaded_file)
                #                 extracted_images.extend([{
                #                     'source': uploaded_file.name,
                #                     'type': 'pptx',
                #                     **img
                #                 } for img in pptx_images])
                            
                #             elif uploaded_file.name.endswith('.pdf'):
                #                 # Calculate file hash
                #                 file_content = uploaded_file.read()
                #                 file_hash = test_calculate_file_hash(file_content)
                                
                #                 # Check if file exists in database with same hash
                #                 doc_data = db.get_document(uploaded_file.name)
                #                 if doc_data and doc_data["file_hash"] == file_hash:
                #                     if st.session_state.debug_mode:
                #                         st.write(f"Using cached data from database for PDF: {uploaded_file.name}")
                #                     pdf_texts.append({
                #                         "name": uploaded_file.name,
                #                         "text": doc_data["content"]["text"],
                #                         "pages": doc_data["content"]["pages"]
                #                     })
                #                 else:
                #                     # Process new PDF file
                #                     uploaded_file.seek(0)
                #                     # Initial way to extracting data
                #                     pdf_reader = PdfReader(uploaded_file)
                #                     text = ""
                #                     pages = []
                #                     for i, page in enumerate(pdf_reader.pages):
                #                         page_text = page.extract_text() or ""
                #                         text += page_text
                #                         pages.append({
                #                             "page_number": i + 1,
                #                             "text": page_text,
                #                             "char_count": len(page_text),
                #                             "word_count": len(page_text.split())
                #                         })
                                    
                #                     result = {
                #                         "text": text,
                #                         "pages": pages,
                #                         "processed_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                #                     }
                                    
                #                     # Save to database
                #                     db.save_document(
                #                         filename=uploaded_file.name,
                #                         file_type="pdf",
                #                         content=result,
                #                         file_hash=file_hash
                #                     )
                                    
                #                     pdf_texts.append({
                #                         "name": uploaded_file.name,
                #                         "text": text,
                #                         "pages": pages
                #                     })

                #                 # ------- Updated - 9/9/25 -------
                #                 uploaded_file.seek(0)  # Reset file pointer for image extraction

                #                 pdf_images = test_extract_images_from_pdf(uploaded_file)
                #                 extracted_images.extend([{
                #                     'source': uploaded_file.name,
                #                     'type': 'pdf',
                #                     **img
                #                 } for img in pdf_images])

                #                 # ------- Till here -------

                #             elif uploaded_file.name.endswith('.csv'):
                #                 df = pd.read_csv(uploaded_file)
                #                 dataframes.append(df)
                #             elif uploaded_file.name.endswith('.xlsx'):
                #                 df = pd.read_excel(uploaded_file)
                #                 for col in df.select_dtypes(include=['object']).columns:
                #                     unique_values_dict[col] = df[col].dropna().unique().tolist()
                #                 dataframes.append(df)
                #             else:
                #                 st.error(f"Unsupported file format: {uploaded_file.name}")
                #                 continue
                            
                #         except Exception as e:
                #             st.error(f"Error loading file '{uploaded_file.name}': {e}")
                #             continue

                #     # Store extracted images in session state
                #     st.session_state['extracted_images'] = extracted_images

                #     # Process PDFs into chunks
                #     if pdf_texts:
                #         combined_text = "\n".join([pdf["text"] for pdf in pdf_texts])
                #         text_splitter = RecursiveCharacterTextSplitter(
                #             chunk_size=1000,
                #             chunk_overlap=200,
                #             length_function=len
                #         )
                #         chunks = text_splitter.split_text(combined_text)
                #         st.session_state['pdf_chunks'] = chunks

                #     if dataframes:
                #         # st.write('dataframes')
                #         sales_data = SmartDatalake(dataframes, config={"llm": llm, "use_error_correction_framework": True, "data_dict": data_dict})
                #     else:
                #         sales_data = None
                # else:
                #     sales_data = None

                # query = st.session_state.get('current_query', None)

                # if query and (pdf_texts or ppt_texts) and not sales_data:
                #     try:
                #         responses = []
                        
                #         # Process PPTs
                #         for ppt_name, ppt_data in [(ppt["name"], ppt) for ppt in ppt_texts]:
                #             if st.session_state.debug_mode:
                #                 st.write(f"Analyzing PPT: {ppt_name}")
                            
                #             try:
                #                 # Get document from database
                #                 doc_data = db.get_document(ppt_name)
                #                 if doc_data:
                #                     # Use slides/pages for PPT files
                #                     slides_data = {
                #                         "pages": doc_data["content"]["slides/pages"]  # Map slides to pages format
                #                     }
                #                     response, total_tok = test_process_pdf_query_page_wise(query, slides_data)
                #                     add_token_usage(token_count=total_tok, query_text="For processing pdf page wise in PPTX",usage_type="PDF page wise query in PPTX.")
                #                     if "No relevant information found" not in response:
                #                         responses.append({
                #                             "source": ppt_name,
                #                             "type": "ppt",
                #                             "content": response
                #                         })
                #             except Exception as e:
                #                 if st.session_state.debug_mode:
                #                     st.error(f"Error processing PPT {ppt_name}: {str(e)}")
                #                 continue
                        
                #         # Process PDFs
                #         for pdf_name, pdf_data in [(pdf["name"], pdf) for pdf in pdf_texts]:
                #             if st.session_state.debug_mode:
                #                 st.write(f"Analyzing PDF: {pdf_name}")
                            
                #             try:
                #                 # Get document from database
                #                 doc_data = db.get_document(pdf_name)
                #                 if doc_data:
                #                     response, total_toke = test_process_pdf_query_page_wise(query, doc_data["content"])
                #                     add_token_usage(token_count=total_toke, query_text="For processing pdf page wise",usage_type="PDF page wise query.")
                #                     if response != "No relevant information found in the document to answer this question.":
                #                         responses.append({
                #                             "pdf_name": pdf_name,
                #                             "response": response
                #                         })
                #             except Exception as e:
                #                 if st.session_state.debug_mode:
                #                     st.error(f"Error processing PDF {pdf_name}: {str(e)}")
                #                 continue

                #         # Synthesize all responses
                #         if responses:
                #             try:
                #                 synthesis_prompt = f"""
                #                 Based on the following information from various sources:
                #                 {json.dumps(responses, indent=2)}
                                
                #                 Provide a comprehensive answer to: {query}
                                
                #                 Requirements:
                #                 1. Synthesize all relevant information
                #                 2. For each piece of information, cite its source (PPT or PDF filename)
                #                 3. Present information in a clear, logical flow
                #                 4. Focus only on relevant insights
                #                 5. Format the response as follows:
                #                     - Main answer with insights
                #                     - Sources section listing which files contributed to the answer
                #                 """
                                
                #                 final_response = client.chat.completions.create(
                #                     model="gpt-4o",
                #                     messages=[
                #                         {"role": "system", "content": "You are synthesizing information from multiple sources, providing clear answers with proper source citations."},
                #                         {"role": "user", "content": synthesis_prompt}
                #                     ],
                #                     temperature=0,
                #                     max_tokens=1000
                #                 )
                #                 tokens_used = final_response.usage.total_tokens
                #                 add_token_usage(tokens_used, "final response", usage_type="Unstructured Data")
                #                 final_insight = final_response.choices[0].message.content
                #                 st.write(final_insight)
                #                 print(final_response.usage, 'Final response')
                #                 syn_insights = final_insight
                #                 # # Update chat history
                #                 # for chat in st.session_state['chat_history']:
                #                 #     if chat["query"] == query:
                #                 #         chat["response"] = final_insight
                #                 #         break
                #                 # auto_save_chat_history()
                #             except Exception as e:
                #                 if st.session_state.debug_mode:
                #                     st.error(f"Error synthesizing responses: {str(e)}")
                #                 st.error("An error occurred while processing your query. Please try again.")
                #         else:
                #             st.write("No relevant information found in any of the uploaded documents.")

                #     except Exception as e:
                #         if st.session_state.debug_mode:
                #             st.error(f"Error in query processing: {str(e)}")
                #         st.error("An error occurred while processing your query. Please try again.")
                #     finally:
                #         st.session_state.should_query = False

            if isinstance(syn_dataframe, pd.DataFrame) and not syn_dataframe.empty and syn_insights != "":
                syn_results, total_tokens_syn = engine.generate_synthesis_text(result["original_query"], syn_dataframe, syn_insights)     
                st.markdown(syn_results)
                add_token_usage(total_tokens_syn, result["original_query"], "For Sysnthesis")
        st.session_state.triangulation = None
# Till here
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    if st.session_state.should_run_filtered:
        with st.spinner("Processing filtered analysis..."):
            # Before filtering the result, I want give sql table for the master query.
            y_processor = st.session_state.query_processor
            result = y_processor.process_query(st.session_state.last_query)
            y_intent = result['intent']
            add_token_usage(result['total_tokens'], st.session_state.last_query, usage_type="Intent Classification")

            engine = st.session_state.engine

            if y_intent == 'compare':
                init_sql, tokens_used_for_init_sql = engine.generate_compare_sql(result["original_query"], specific_implementation=st.session_state.specific_impl)
            else:
                init_sql, tokens_used_for_init_sql = engine.generate_simple_sql(result["original_query"], specific_implementation=st.session_state.specific_impl)
            # st.code(init_sql, language="sql")
            add_token_usage(tokens_used_for_init_sql, result["original_query"], usage_type="Initial SQL generation")

            # Validate/fix if desired
            validation_results = engine.validate_queries_with_explain([{"prompt": result["original_query"], "sql": init_sql}])
            print(validation_results)
            if validation_results["failed"]:
                fix_results = engine.fix_failed_queries_with_llm(validation_results["failed"])
                # print(fix_results)
                add_token_usage(fix_results['fixed_results'][0]['token_used'], result["original_query"], usage_type="For Fixing failed queries.")
                print(fix_results['fixed_results'][0]['llm_suggestion'])
                fixed_sql = fix_results['fixed_results'][0]['llm_suggestion']
                cleaned_query = fixed_sql.replace("```sql", "").replace("```", "").replace("\n", "").strip()
                try:
                    result_df = engine.execute_sql(cleaned_query)
                    des_sql, toke = engine.describe_sql(cleaned_query)
                    add_token_usage(toke, "SQL description", "For Description")
                    st.session_state['last_generated_sql'] = cleaned_query
                    st.session_state['query_sql_map'][result["original_query"]] = cleaned_query
                    # st.dataframe(result_df)
                    # For Showing Initial Sql table
                    st.session_state['main_answer_df'] = result_df
                    st.session_state['main_answer_des'] = des_sql
                except Exception as e:
                    # st.error(f"Failed to execute SQL: {e}")
                    st.write("There's no data related to the question in the database.")
                
            elif validation_results["successful"]:
                try:
                    result_df = engine.execute_sql(init_sql)
                    des_sql, toke = engine.describe_sql(init_sql)
                    add_token_usage(toke, "SQL description", "For Description")
                    st.session_state['last_generated_sql'] = init_sql
                    st.session_state['query_sql_map'][result["original_query"]] = init_sql
                    # st.dataframe(result_df)
                    # For Showing Initial Sql table
                    st.session_state['main_answer_df'] = result_df
                    st.session_state['main_answer_des'] = des_sql
                except Exception as e:
                    st.write("There's no data related to the question in the database.")

            # -------------------------------------------------------------------------------
            prompts_to_drill = st.session_state.database_previous_prompts
            filtered_result = engine.handle_prompt(st.session_state.last_query, intent=y_intent, specific_implementation=st.session_state.specific_impl, previous_prompts=prompts_to_drill[:-1])
            print("###############################################")
            print(filtered_result)
            if y_intent != 'simple' and y_intent != 'compare':
                add_token_usage(filtered_result['total_tokens'], st.session_state.last_query, usage_type="Drill down question with SQL generation")

            print("###############################################")
            # Store results in session state for next step
            if y_intent == 'simple':
                st.session_state.filtered_results = filtered_result
                st.session_state.intent_type = "simple"
                st.session_state.should_run_filtered = False
                st.session_state.should_show_selection = False
            if y_intent == 'compare':
                st.session_state.filtered_results = filtered_result
                st.session_state.intent_type = "compare"
                st.session_state.should_run_filtered = False
            elif y_intent == 'analysis':
                if hasattr(filtered_result, 'get') and "sub_prompts_sql" in filtered_result:
                    validation = engine.validate_queries_with_explain(filtered_result["sub_prompts_sql"])
                else:
                    validation = {"successful": [], "failed": []}
                st.session_state.filtered_results = validation
                st.session_state.intent_type = "analysis"
                st.session_state.should_run_filtered = False
                st.session_state.should_show_selection = True

    # --- Always Show Main Answer Table --- #
    if st.session_state['main_answer_df'] is not None and st.session_state['main_answer_des'] is not None:
        
        df_to_show = st.session_state['main_answer_df'].copy()
        # Format numeric columns with commas and two decimals
        df = df_to_show.copy()

        # Function for Formatting DF
        df = format_df(df)

        # Show without index
        st.dataframe(df, hide_index=True)
        st.write(st.session_state['main_answer_des'])


    # ----- For Analysis Intent: Show Checklist ----
    if st.session_state.get("should_show_selection") and st.session_state.get("filtered_results"):
        engine = st.session_state.engine
        successful = st.session_state.filtered_results.get("successful", []).copy() # ensure copy, avoid mutation
        failed = st.session_state.filtered_results.get("failed", [])
        newly_fixed = []
        if failed:
            print('About to fix failed queries. Failed=', failed)
            print('Type:', type(failed))
            fix_results = engine.fix_failed_queries_with_llm(failed)
            print(fix_results, 'Fixing Failed Queries %^&*@#')
            for fix in fix_results["fixed_results"]:
                if fix.get('explain_success'):
                    fixed_prompt = {
                        "prompt": fix["prompt"],
                        "sql": fix["llm_suggestion"]
                    }
                    successful.append(fixed_prompt)
                    newly_fixed.append(fixed_prompt)
                    add_token_usage(fix.get('token_used', 0), fix["prompt"], usage_type="For Fixing failed queries.")
                else:
                    st.warning(f"Could not automatically fix failed query: {fix['prompt']}. Please review manually.")

        # -- Store updated list for the next steps --
        prompts = [item["prompt"] for item in successful]
        options = prompts + ["Query Knowledge Base"]
        st.session_state.all_successful_for_selection = successful  # Save for access in next UI section

        st.markdown("### Select one or more analyses to run:")

        # Keep checked state in session
        if (
            "checkbox_states" not in st.session_state or
            len(st.session_state.checkbox_states) != len(options) or
            st.session_state.get("checkbox_option_list") != options
        ):
            st.session_state.checkbox_states = [False] * len(options)
            st.session_state.checkbox_option_list = options.copy()

        # Render checkboxes with persistent state
        checked = []
        for i, option in enumerate(options):
            st.session_state.checkbox_states[i] = st.checkbox(
                option,
                value=st.session_state.checkbox_states[i],
                key=f"chk_{i}"
            )
            if st.session_state.checkbox_states[i]:
                checked.append(option)

        submit_btn = st.button("Submit", key="submit_filtered_btn", disabled=len(checked) == 0)

        if submit_btn:
            st.session_state.selected_prompts = list(checked)
            st.session_state.should_show_selection = False  # hide checklist after submit

    # ----- Show Final Filtered and/or Unfiltered Answers -----
    if st.session_state.get("selected_prompts") is not None:
        all_success = st.session_state.get('all_successful_for_selection') or \
        st.session_state.filtered_results.get("successful", []) or []
        prompt_to_sql = {item["prompt"]: item["sql"] for item in all_success}

        # result = y_processor.process_query(st.session_state.last_query)
        # y_intent = result['intent']

        engine = st.session_state.engine

        for prompt in st.session_state.selected_prompts:
            if prompt != "Query Knowledge Base":
                st.markdown(f"**Filtered analysis for:** {prompt}")
                sql = prompt_to_sql.get(prompt, "No SQL for this prompt.")
                # st.code(sql, language="sql")
                # Here you can run/display SQL result as needed
                # Validate/fix if desired
                # ================================
                # For Validation
                validation_results = engine.validate_queries_with_explain([{"prompt": prompt, "sql": sql}])
                print(validation_results)

                if validation_results["failed"]:
                    st.warning(f"Could not automatically fix failed query: {prompt}. Please review manually.")
                    # fix_results = engine.fix_failed_queries_with_llm(validation_results["failed"])
                    # # print(fix_results)
                    # add_token_usage(fix_results['fixed_results'][0]['token_used'], prompt, usage_type="For Fixing failed queries.")
                    # sql_cleaned_query = sql.replace("```sql", "").replace("```", "").replace("\n", "").strip()
                    # result_df = engine.execute_sql(sql_cleaned_query)
                    # des_sql, toke = engine.describe_sql(sql_cleaned_query)
                    # add_token_usage(toke, "SQL description", "For Description")
                    # st.session_state['query_sql_map'][prompt] = sql_cleaned_query
                    # df = result_df.copy()
                    # # Reset index to remove index column from output
                    # # Function for Formatting DF
                    # df = format_df(df)
                    # st.dataframe(df, hide_index=True)
                    # st.write(des_sql)
                    
                elif validation_results["successful"]:
                    result_df = engine.execute_sql(sql)
                    des_sql, toke = engine.describe_sql(sql)
                    add_token_usage(toke, "SQL description", "For Description")
                    st.session_state['query_sql_map'][prompt] = sql
                    df = result_df.copy()
                    # Function for Formatting DF
                    df = format_df(df)
                    st.dataframe(df, hide_index=True)
                    st.write(des_sql)
                    # sql_cleaned_query = sql.replace("```sql", "").replace("```", "").replace("\n", "").strip()
                    # result_df = engine.execute_sql(sql_cleaned_query)
                    # st.dataframe(result_df)
                # ===============================
        if "Query Knowledge Base" in st.session_state.selected_prompts:
            st.markdown("---\n**Query Knowledge Base:**")
            # Implement Updated Query Base Knowledge here.

        # Clean up ALL checklist state for next use
        st.session_state.selected_prompts = None
        st.session_state.checkbox_states = []
        st.session_state.checkbox_option_set = set()
        st.session_state.filtered_results = None
        st.session_state.intent_type = None

    display_token_usage()

# Assume this dictionary saved in session state:
query_sql_map = st.session_state.get('query_sql_map', {})
# print(query_sql_map)
# Sidebar expanded section for queries
with st.sidebar.expander("Queries History", expanded=True):
    for i, user_query in enumerate(query_sql_map.keys()):
        if st.button(user_query, key=f"history_btn_{i}"):
            # When user clicks, load stored SQL query into session state
            st.session_state['selected_sql_for_edit'] = query_sql_map[user_query]
            st.session_state['sql_text_area_val'] = query_sql_map[user_query]   # <-- programmatically update text area
            st.session_state['selected_user_query_for_sql'] = user_query  # <-- Save the user query text

# On first run, if sql_text_area_val not set, provide a default (not strictly necessary if you want it blank)
if 'sql_text_area_val' not in st.session_state:
    st.session_state['sql_text_area_val'] = st.session_state.get('last_generated_sql', '')

# SQL Tab

with tab2:
    st.subheader('Generated SQL Query')
    # Show selected user question above SQL input if available
    selected_question = st.session_state.get('selected_user_query_for_sql', '')
    if selected_question:
        st.markdown(f"<p style='font-size:18px; font-weight:bold;'>Selected Question: {selected_question}</p>", unsafe_allow_html=True)
    sql_query = st.text_area("SQL Query:", key="sql_text_area_val", height=200)

    crud_keywords = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "CREATE"]

    if st.button("Execute SQL Query"):
        # Check for CRUD keywords (case-insensitive)
        sql_query_upper = sql_query.upper()
        if any(kw in sql_query_upper for kw in crud_keywords):
            st.warning("⚠️ Access denied: CRUD operations (INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE) are not allowed.")
        else:
            try:
                df_result = st.session_state.engine.execute_sql(sql_query)
                df = df_result.copy()
                df = format_df(df)

                if df_result is not None and not df_result.empty:
                    st.write("Query Result:")
                    st.dataframe(df, hide_index=True)
                else:
                    st.info("No data returned from query.")
            except Exception as e:
                st.error(f"Failed to execute SQL: {e}")


# Function to load latest chat history
def load_latest_chat_history():
    """Automatically load the most recent chat history file"""
    try:
        os.makedirs('chat_history', exist_ok=True)
        chat_history_files = [f for f in os.listdir('chat_history') if f.startswith('chat_history_') and f.endswith('.json')]
        if not chat_history_files:
            return
        latest_file = max(chat_history_files)
        file_path = os.path.join('chat_history', latest_file)
        if not st.session_state['chat_history']:
            with open(file_path, 'r', encoding='utf-8') as f:
                st.session_state['chat_history'] = json.load(f)
    except Exception as e:
        st.error(f"Error loading chat history: {e}")

load_latest_chat_history()

# Chat History tab
with tab3:
    st.header("Chat History")
    if st.session_state['chat_history']:
        chats_by_date = {}
        for chat in st.session_state['chat_history']:
            date = chat.get('timestamp', 'No Date').split(' ')[0]
            if date not in chats_by_date:
                chats_by_date[date] = []
            chats_by_date[date].append(chat)
        
        for date in sorted(chats_by_date.keys(), reverse=True):
            st.subheader(date)
            for chat in chats_by_date[date]:
                with st.expander(f"Q: {chat['query'][:100]}..."):
                    st.write("**Question:**")
                    st.write(chat['query'])
                    st.write("**Answer:**")
                    if chat['response']:
                        st.write(chat['response'])
                    else:
                        st.write("*No response recorded*")
                    if 'feedback' in chat:
                        st.write("**Feedback:**", chat['feedback'])
                    if 'timestamp' in chat:
                        st.write("*Timestamp:*", chat['timestamp'])
    else:
        st.info("No chat history available. Start a conversation to create history.")

# Function to handle feedback (unchanged)
def handle_feedback(chat_idx, feedback):
    st.session_state['chat_history'][chat_idx]['feedback'] = feedback

# if os.name == 'nt':  # Windows
#     pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'