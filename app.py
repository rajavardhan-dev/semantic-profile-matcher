import streamlit as st
import pandas as pd
from  sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

#1.dashboard laout
st.set_page_config(page_title = "AI RECURIMENT ENGINE", layout = "wide")
#2.optimization: Cache the ai model for rapid local execution
@st.cache_resource
def load_semantic_mode():
  return SentenceTransformer('all-MiniLM-L6-v2')
model = load_semantic_mode()
#3.main dashboard ui ypography
st.title("🧠 Semantic Profile matcher and utomated Recruitment Engine")
st.write("An Enterprise-Level Screening Protoype That utilizes Natural  Language processing(NPL) To Parse, Encode, And Rank Applicant Data Contextually.")
#4.two column workspace layout
col1, col2 = st.columns([1, 1], gap="large")
with col1:
  st.subheader("📋 Step1:Define Role Constraints")
  default_jd = "Looking For A Software Engineer proficient in Python Backend Development, Writing Secure APIs and Managing Relational Database With SQl."
  job_description = st.text_area("Paste Target  Job Description(JD) here:",value = default_jd, height=200)
with col2:
  st.subheader("📁 Upload Candidate profiles ")
  #multiple files drag in and drag out
  uploaded_files = st.file_uploader(
    "Upload Applicant Profiles(.txt files only):",
    type=["txt"],
    accept_multiple_files = True

    
    
  )
  if uploaded_files:
    st.success(f"Successfully staed {len(uploaded_files)} Candidate File(s) For Verification.")
#5.core algorithmetic pipeline execution
st.markdown("---")
if st.button("🚀 Execute Smart Candidate Screening MAtch"):
  #input validation check
  if not job_description.strip():
    st.error("ERROR: Please Provide A valid Job Description To Initialize Vector Matrix Mapping.")
  elif not uploaded_files:
    st.error("ERROR: Please Provide Atleast One Candidate  .txt File To Populate Application Pool.")
  else:
    with st.spinner("Executing NLP Pipeline: Transforming Text Entries Into Senamtic Vector Arrays..."):


      #convert unstructured job description into a mathematical vector embedding
      jd_vector = model.encode([job_description])
      match_results = []
      #next phase: process each uploaded file through the streaming data channel
      for file in uploaded_files:
        #read raw byte data and decode it into standard text string
        raw_byte  = file.read()
        candidate_profile_text = raw_byte.decode("utf-8")
        #convert the individual candidate text into its corresponding vector embedding
        profile_vector = model.encode([candidate_profile_text])
        #next pahse:calcuate the mathematicla cosine similarity score matrix between vectors
        similarity_matrix = cosine_similarity(jd_vector,profile_vector)
        percentage_score = float(similarity_matrix[0][0])*100
        #extract clean filename  to serve as candidate identity
        candidate_identity = file.name.replace(".txt","").replace("_"," ").title()
        match_results.append({
          "candidate_filename / profile":candidate_identity,
          "Contextual_match_score":percentage_score,
          "Extracted_text_preview":candidate_profile_text[:90]+ "..."
        })
      #next pahse:construct and sort the final analytical database table
      df_results = pd.DataFrame(match_results)
      df_results = df_results.sort_values(by="Contextual_match_score",ascending=False)
      #format numbers for clean presentation rendering
      df_results["Contextual_match_score"] = df_results["Contextual_match_score"].map("{:.2f}%".format)
      #display the interactive leadboard inteface
      st.success("✅ Algorithmic Matching Matrix Processing Complete! Results Rank_Ordered:")
      st.dataframe(df_results,use_container_width=True,hide_index=True)



