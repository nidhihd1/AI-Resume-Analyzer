import fitz
import gradio as gr
from ollama import chat
import matplotlib.pyplot as plt

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "qwen2.5:3b"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ============================================================
# EMBEDDING MODEL
# ============================================================

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


# ============================================================
# GLOBAL INTERVIEW STATE
# ============================================================

interview_state = {
    "resume": "",
    "job_description": "",
    "vector_db": None,
    "question_number": 0,
    "total_questions": 5,
    "questions": [],
    "answers": [],
    "scores": [],
    "feedback": []
}


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_resume_text(pdf_path):

    document = fitz.open(pdf_path)

    text = ""

    for page in document:
        text += page.get_text()

    document.close()

    return text


# ============================================================
# CREATE RESUME VECTOR DATABASE
# ============================================================

def create_resume_vector_db(resume_text):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = text_splitter.split_text(resume_text)

    if not chunks:
        chunks = [resume_text]

    vector_db = FAISS.from_texts(
        chunks,
        embeddings
    )

    return vector_db


# ============================================================
# RETRIEVE RELEVANT RESUME INFORMATION
# ============================================================

def retrieve_resume_context(vector_db, query):

    if vector_db is None:
        return ""

    results = vector_db.similarity_search(
        query,
        k=3
    )

    context = "\n\n".join(
        result.page_content
        for result in results
    )

    return context


# ============================================================
# INTERVIEW SCORE CHART
# ============================================================

def create_score_chart():

    scores = interview_state["scores"]

    if not scores:
        return None

    question_numbers = list(
        range(1, len(scores) + 1)
    )

    fig = plt.figure(figsize=(8, 4))

    plt.plot(
        question_numbers,
        scores,
        marker="o"
    )

    plt.ylim(0, 10)

    plt.xticks(question_numbers)

    plt.xlabel("Question")

    plt.ylabel("Score / 10")

    plt.title("Interview Performance")

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    return fig


# ============================================================
# INTERVIEW PERFORMANCE DASHBOARD
# ============================================================

def create_dashboard():

    scores = interview_state["scores"]

    if not scores:
        return "No interview data available."

    total = len(scores)

    average = sum(scores) / total

    highest = max(scores)

    lowest = min(scores)

    if average >= 8:
        readiness = "🟢 READY FOR INTERVIEW"
    elif average >= 6:
        readiness = "🟡 ALMOST READY"
    else:
        readiness = "🔴 NEEDS MORE PRACTICE"

    question_scores = ""

    for i, score in enumerate(scores, start=1):

        if score >= 8:
            indicator = "🟢"
        elif score >= 6:
            indicator = "🟡"
        else:
            indicator = "🔴"

        question_scores += (
            f"| Question {i} | "
            f"{indicator} **{score:.1f}/10** |\n"
        )

    job_description = interview_state.get(
        "job_description",
        ""
    )

    if job_description:
        interview_mode = "🎯 Job-Specific Interview"
    else:
        interview_mode = "📄 Resume-Based Interview"

    dashboard = f"""
# 🏆 Interview Performance Dashboard

### {interview_mode}

## ⭐ Overall Score

# {average:.1f} / 10

### {readiness}

---

## 📊 Performance Summary

| Metric | Result |
|---|---:|
| Questions Completed | **{total}** |
| Average Score | **{average:.1f}/10** |
| Highest Score | **{highest:.1f}/10** |
| Lowest Score | **{lowest:.1f}/10** |

---

## 📝 Question-wise Performance

| Question | Score |
|---|---:|
{question_scores}

---

## 🎯 Interview Assessment

"""

    if average >= 8:
        dashboard += """
**Excellent performance.** 🎉

You demonstrated strong technical understanding,
good communication and strong interview readiness.
"""
    elif average >= 6:
        dashboard += """
**Good performance with room for improvement.** 👍

You have a reasonable foundation, but should continue
practicing the weaker areas before your interview.
"""
    else:
        dashboard += """
**More preparation is recommended.** 📚

Focus on strengthening technical knowledge,
answer structure and communication before interviews.
"""

    return dashboard


# ============================================================
# OLLAMA FUNCTION
# ============================================================

def ask_ai(prompt):

    response = chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# ============================================================
# RESUME ANALYZER
# ============================================================

def analyze_resume(pdf_file):

    if pdf_file is None:
        return "⚠️ Please upload a resume."

    try:

        resume_text = extract_resume_text(pdf_file)

        if not resume_text.strip():
            return "⚠️ Could not extract text from this PDF."

        prompt = f"""
You are an expert AI Resume Analyzer and Career Advisor.

Analyze the following resume carefully.

RESUME:
{resume_text}

Return the analysis using EXACTLY these sections:

# Resume Score

Give an overall score out of 100.

# Candidate Summary

Give a concise professional summary.

# Technical Skills

Group the technical skills into categories.

# Soft Skills

List relevant soft skills.

# Education

Summarize education.

# Projects

List important projects and technologies used.

# Experience

Summarize internships, hackathons and professional experience.

# Strengths

Give the 5 strongest aspects of the resume.

# Areas for Improvement

Give the 5 most important weaknesses or areas that can be improved.

# Missing Skills

Identify useful skills that appear to be missing.

# ATS Recommendations

Give practical recommendations to make the resume more ATS-friendly.

# Final Recommendation

Give a short conclusion about the candidate's current resume.

Do not invent information that does not exist in the resume.
"""

        return ask_ai(prompt)

    except Exception as e:

        return f"""
# ❌ Error

Something went wrong while analyzing the resume.

Error:

{e}
"""


# ============================================================
# ADVANCED JOB MATCHER
# ============================================================

def match_job(pdf_file, job_description):

    if pdf_file is None:
        return "⚠️ Please upload your resume."

    if not job_description.strip():
        return "⚠️ Please paste the job description."

    try:

        resume_text = extract_resume_text(pdf_file)

        if not resume_text.strip():
            return "⚠️ Could not extract text from the resume."

        prompt = f"""
You are an expert AI Recruitment and Career Advisor.

Compare the candidate's resume with the job description.

================ RESUME ================

{resume_text}

================ JOB DESCRIPTION ================

{job_description}

Provide:

# Job Match Score

Give a score from 0 to 100 and briefly explain it.

# Matching Skills

List skills present in both the resume and job description.

# Missing Skills

List important job requirements that are not clearly
present in the resume.

# Skill Gap Analysis

Rank the gaps as:

1. High Priority
2. Medium Priority
3. Low Priority

# Relevant Experience

Identify projects, internships, coursework or experience
that are relevant to this job.

# ATS Keyword Comparison

## Keywords Already Present

List important matching keywords.

## Missing Keywords

List important keywords absent from the resume.

Do not recommend keywords unrelated to the candidate.

# Learning Recommendations

Recommend skills or technologies the candidate should learn.

# Resume Recommendations

Suggest specific changes to improve the resume for this role.

# Hiring Perspective

Answer:

1. Would you shortlist this candidate?
2. Why?
3. What could prevent shortlisting?
4. What should the candidate improve?

# Final Recommendation

Give a concise final assessment.

Do not invent information.
"""

        return ask_ai(prompt)

    except Exception as e:

        return f"""
# ❌ Error

Something went wrong while comparing the resume and job description.

Error:

{e}
"""


# ============================================================
# START INTERVIEW
# ============================================================

def start_interview(
    pdf_file,
    job_description,
    interview_type,
    difficulty,
    number_of_questions
):

    if pdf_file is None:
        return "⚠️ Please upload your resume.", "", ""

    try:

        # ----------------------------------------------------
        # Convert selected number to integer
        # ----------------------------------------------------

        number_of_questions = int(number_of_questions)

        job_description = (job_description or "").strip()

        # ----------------------------------------------------
        # Extract resume
        # ----------------------------------------------------

        resume_text = extract_resume_text(pdf_file)

        if not resume_text.strip():
            return "⚠️ Could not extract text from the resume.", "", ""

        # ----------------------------------------------------
        # Create FAISS vector database
        # ----------------------------------------------------

        vector_db = create_resume_vector_db(
            resume_text
        )

        # ----------------------------------------------------
        # Store interview information
        # ----------------------------------------------------

        interview_state["resume"] = resume_text

        interview_state["job_description"] = job_description

        interview_state["vector_db"] = vector_db

        interview_state["total_questions"] = number_of_questions

        # ----------------------------------------------------
        # Reset interview
        # ----------------------------------------------------

        interview_state["question_number"] = 1

        interview_state["questions"] = []

        interview_state["answers"] = []

        interview_state["scores"] = []

        interview_state["feedback"] = []

        # ----------------------------------------------------
        # Retrieve relevant resume information
        # ----------------------------------------------------

        if job_description:

            query = f"""
            Find resume information relevant to this job description.

            Job Description:
            {job_description}

            Focus on:
            - matching skills
            - projects
            - technologies
            - experience
            - education
            """

        else:

            query = f"""
            Find important information from this resume that can
            be used for a {interview_type} interview at
            {difficulty} difficulty.

            Focus on projects, skills, technologies,
            education and experience.
            """

        relevant_context = retrieve_resume_context(
            vector_db,
            query
        )

        # ----------------------------------------------------
        # Generate first question
        # ----------------------------------------------------

        prompt = f"""
You are conducting a professional software engineering interview.

Relevant information retrieved from the candidate's resume:

{relevant_context}

Interview Type:
{interview_type}

Difficulty:
{difficulty}

Target Job Description:
{job_description if job_description else "No specific job description provided."}

This is Question 1 of {number_of_questions}.

Generate ONE interview question.

The question should test the candidate's knowledge,
experience or technical decision-making.

If a job description is provided:

1. Prioritize skills required by the job.
2. Ask about technologies mentioned in the job.
3. Connect questions to projects or experience in the resume.
4. Identify relevant gaps between the resume and job requirements.
5. Do not claim the candidate has experience they do not have.

If no job description is provided, conduct a normal
resume-based interview.

Do not invent technologies or experiences that are not
present in the resume or job description.

Return ONLY the question.
"""

        question = ask_ai(prompt)

        interview_state["questions"].append(
            question
        )

        progress = (
            f"### Question 1 of {number_of_questions}"
        )

        return progress, question, ""

    except Exception as e:

        return (
            f"❌ Error: {e}",
            "",
            ""
        )


# ============================================================
# SUBMIT INTERVIEW ANSWER
# ============================================================

def submit_interview_answer(answer):

    if not interview_state["resume"]:

        return (
            "⚠️ Please start an interview first.",
            "",
            "",
            "Please start an interview first.",
            "",
            None
        )

    if not answer.strip():

        return (
            "⚠️ Please enter your answer.",
            interview_state["questions"][-1],
            answer,
            f"### Question "
            f"{interview_state['question_number']} "
            f"of "
            f"{interview_state['total_questions']}",
            "",
            None
        )

    try:

        # ----------------------------------------------------
        # Current question
        # ----------------------------------------------------

        current_question = (
            interview_state["questions"][-1]
        )

        resume_text = interview_state["resume"]

        total_questions = (
            interview_state["total_questions"]
        )

        # ----------------------------------------------------
        # Evaluate answer
        # ----------------------------------------------------

        evaluation_prompt = f"""
You are an expert software engineering interviewer.

Candidate Resume:

{resume_text}

Interview Question:

{current_question}

Candidate Answer:

{answer}

Evaluate the answer.

Return EXACTLY:

SCORE: X/10

FEEDBACK:
Give concise professional feedback.

STRENGTHS:
List the strongest parts.

IMPROVEMENTS:
List what could be improved.

Do not ask another question.
"""

        evaluation = ask_ai(
            evaluation_prompt
        )

        # ----------------------------------------------------
        # Extract score
        # ----------------------------------------------------

        score = 5

        try:

            score_text = (
                evaluation
                .split("SCORE:")[1]
            )

            score_text = (
                score_text
                .split("/10")[0]
            )

            score = float(
                score_text.strip()
            )

        except:

            score = 5

        # ----------------------------------------------------
        # Save interview data
        # ----------------------------------------------------

        interview_state["answers"].append(
            answer
        )

        interview_state["scores"].append(
            score
        )

        interview_state["feedback"].append(
            evaluation
        )

        # ====================================================
        # CHECK IF INTERVIEW IS FINISHED
        # ====================================================

        if (
            interview_state["question_number"]
            >= total_questions
        ):

            final_report = (
                generate_final_report()
            )

            dashboard_report = (
                create_dashboard()
            )

            chart = (
                create_score_chart()
            )

            return (
                evaluation,
                "## 🏆 Interview Completed\n\n"
                + final_report,
                "",
                "### 🏆 Interview Completed",
                dashboard_report,
                chart
            )

        # ====================================================
        # GENERATE NEXT QUESTION USING RAG
        # ====================================================

        interview_state["question_number"] += 1

        question_number = (
            interview_state["question_number"]
        )

        # ----------------------------------------------------
        # Create RAG search query
        # ----------------------------------------------------

        job_description = interview_state["job_description"]

        query = f"""
        Find relevant information from the candidate's resume
        for generating the next interview question.

        Previous interview question:

        {current_question}

        Candidate's previous answer:

        {answer}

        Target Job Description:

        {job_description if job_description else "No specific job description."}

        Find relevant:
        - resume projects
        - technical skills
        - technologies
        - experience
        - achievements
        - job requirements
        - potential skill gaps

        Prioritize information that connects the candidate's
        resume and previous answer with the target job.
        """

        # ----------------------------------------------------
        # Retrieve relevant resume information
        # ----------------------------------------------------

        relevant_context = retrieve_resume_context(
            interview_state["vector_db"],
            query
        )

        # ----------------------------------------------------
        # Generate next question
        # ----------------------------------------------------

        next_question_prompt = f"""
You are an adaptive software engineering interviewer.

You are conducting Question {question_number}
of {total_questions}.

Relevant information retrieved from the candidate's resume:

{relevant_context}

Target Job Description:

{job_description if job_description else "No specific job description provided."}

Previous interview question:

{current_question}

Candidate's previous answer:

{answer}

Generate the next interview question.

Rules:

1. Do not repeat the previous question.

2. Consider the candidate's previous answer.

3. Base the question on the retrieved resume information.

4. If a target job description is provided, make the
   question relevant to that job.

5. Prioritize important skills and technologies required
   by the target job.

6. Connect job requirements to projects or experience
   actually present in the resume.

7. If the candidate lacks a required skill, you may ask
   a conceptual question about that skill.

8. If the previous answer was strong, make the next
   question slightly more challenging.

9. If the previous answer was weak, ask a clarifying
   or foundational question.

10. Do not invent candidate experience.

11. Return ONLY the interview question.

Do not provide an answer.
"""

        next_question = ask_ai(
            next_question_prompt
        )

        interview_state["questions"].append(
            next_question
        )

        # ----------------------------------------------------
        # Update progress
        # ----------------------------------------------------

        progress_text = (
            f"### Question {question_number} "
            f"of {total_questions}"
        )

        # ----------------------------------------------------
        # Return results
        # ----------------------------------------------------

        return (
            evaluation,
            next_question,
            "",
            progress_text,
            "",
            None
        )

    except Exception as e:

        return (
            f"❌ Error: {e}",
            "",
            "",
            "Interview error",
            "",
            None
        )


# ============================================================
# FINAL INTERVIEW REPORT
# ============================================================

def generate_final_report():

    scores = interview_state["scores"]

    if not scores:
        return "No interview data available."

    average_score = (
        sum(scores) / len(scores)
    )

    score_details = ", ".join(
        f"{score:.1f}/10"
        for score in scores
    )

    feedback_text = "\n\n".join(
        interview_state["feedback"]
    )

    total_questions = (
        interview_state["total_questions"]
    )

    prompt = f"""
You are an expert interview evaluator.

The candidate completed a {total_questions}-question
software engineering interview.

Individual Scores:

{score_details}

Average Score:

{average_score:.1f}/10

Interview Feedback:

{feedback_text}

Create a final interview performance report.

Return EXACTLY these sections:

# Overall Score

Give the overall score out of 10.

# Technical Knowledge

Assess the candidate's technical understanding.

# Communication

Assess how clearly and effectively the candidate
communicated their answers.

# Strengths

List the candidate's strongest areas.

# Areas for Improvement

List the most important weaknesses.

# Interview Performance

Describe how the candidate performed overall.

# Recommendations

Give practical advice for improving future interviews.

# Final Verdict

Give a short assessment of interview readiness.
"""

    return ask_ai(prompt)


# ============================================================
# RESET INTERVIEW
# ============================================================

def reset_interview():

    interview_state["resume"] = ""

    interview_state["job_description"] = ""

    interview_state["vector_db"] = None

    interview_state["question_number"] = 0

    interview_state["total_questions"] = 5

    interview_state["questions"] = []

    interview_state["answers"] = []

    interview_state["scores"] = []

    interview_state["feedback"] = []

    return (
        "Interview reset.",
        "",
        "",
        "",
        "",
        None,
        ""
    )


# ============================================================
# GRADIO UI
# ============================================================

with gr.Blocks(
    title="AI Career Assistant",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # 🚀 AI Career Assistant

        ### Resume Analysis • Job Matching • AI Interview
        """
    )


    # ========================================================
    # RESUME ANALYZER
    # ========================================================

    with gr.Tab("📄 Resume Analyzer"):

        gr.Markdown(
            "## Analyze Your Resume"
        )

        with gr.Row():

            with gr.Column():

                resume_upload = gr.File(
                    label="Upload Resume (PDF)",
                    file_types=[".pdf"],
                    type="filepath"
                )

                analyze_button = gr.Button(
                    "🔍 Analyze Resume",
                    variant="primary"
                )

            with gr.Column():

                resume_output = gr.Markdown()

        analyze_button.click(
            fn=analyze_resume,
            inputs=resume_upload,
            outputs=resume_output
        )


    # ========================================================
    # JOB MATCHER
    # ========================================================

    with gr.Tab("🎯 Job Matcher"):

        gr.Markdown(
            "## Advanced Job Matching"
        )

        with gr.Row():

            with gr.Column():

                job_resume = gr.File(
                    label="Upload Resume (PDF)",
                    file_types=[".pdf"],
                    type="filepath"
                )

                job_description = gr.Textbox(
                    label="Job Description",
                    placeholder="Paste the complete job description...",
                    lines=15
                )

                match_button = gr.Button(
                    "🎯 Analyze Job Match",
                    variant="primary"
                )

            with gr.Column():

                job_output = gr.Markdown()

        match_button.click(
            fn=match_job,
            inputs=[
                job_resume,
                job_description
            ],
            outputs=job_output
        )


    # ========================================================
    # INTERVIEW AGENT
    # ========================================================

    with gr.Tab("🤖 Interview Agent"):

        gr.Markdown(
            """
            ## 🤖 Adaptive AI Interview

            The interviewer analyzes your resume, retrieves
            relevant information using RAG, asks questions,
            evaluates your answers and adapts the difficulty.
            """
        )

        interview_resume = gr.File(
            label="Upload Resume (PDF)",
            file_types=[".pdf"],
            type="filepath"
        )

        job_description_interview = gr.Textbox(
            label="💼 Job Description (Optional)",
            placeholder="Paste the job description here to make the interview job-specific...",
            lines=10
        )


        # ----------------------------------------------------
        # INTERVIEW SETTINGS
        # ----------------------------------------------------

        with gr.Row():

            interview_type = gr.Dropdown(
                choices=[
                    "Technical",
                    "HR / Behavioral",
                    "Project Based",
                    "Mixed"
                ],
                value="Technical",
                label="Interview Type"
            )

            difficulty = gr.Dropdown(
                choices=[
                    "Easy",
                    "Medium",
                    "Hard"
                ],
                value="Medium",
                label="Difficulty"
            )

            number_of_questions = gr.Slider(
                minimum=3,
                maximum=15,
                value=5,
                step=1,
                label="Number of Questions"
            )


        gr.Markdown(
            """
            **Choose between 3 and 15 questions for your interview.**
            """
        )


        # ----------------------------------------------------
        # BUTTONS
        # ----------------------------------------------------

        with gr.Row():

            start_button = gr.Button(
                "🎤 Start Interview",
                variant="primary"
            )

            reset_button = gr.Button(
                "🔄 Reset Interview"
            )


        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        progress = gr.Markdown(
            "Upload your resume, choose your settings and click Start Interview."
        )


        # ----------------------------------------------------
        # QUESTION
        # ----------------------------------------------------

        question = gr.Textbox(
            label="🤖 Interviewer",
            lines=4,
            interactive=False
        )


        # ----------------------------------------------------
        # ANSWER
        # ----------------------------------------------------

        answer = gr.Textbox(
            label="🗣️ Your Answer",
            placeholder="Type your answer here...",
            lines=8
        )


        submit_button = gr.Button(
            "📊 Submit Answer",
            variant="primary"
        )


        # ----------------------------------------------------
        # FEEDBACK
        # ----------------------------------------------------

        feedback = gr.Markdown(
            label="Interview Feedback"
        )

        dashboard = gr.Markdown(
            label="📊 Interview Performance Dashboard"
        )

        score_chart = gr.Plot(
            label="📈 Question-wise Performance"
        )


        # ====================================================
        # START INTERVIEW EVENT
        # ====================================================

        start_button.click(
            fn=start_interview,
            inputs=[
                interview_resume,
                job_description_interview,
                interview_type,
                difficulty,
                number_of_questions
            ],
            outputs=[
                progress,
                question,
                feedback
            ]
        )


        # ====================================================
        # SUBMIT ANSWER EVENT
        # ====================================================

        submit_button.click(
            fn=submit_interview_answer,
            inputs=answer,
            outputs=[
                feedback,
                question,
                answer,
                progress,
                dashboard,
                score_chart
            ]
        )


        # ====================================================
        # RESET EVENT
        # ====================================================

        reset_button.click(
            fn=reset_interview,
            outputs=[
                progress,
                question,
                answer,
                feedback,
                dashboard,
                score_chart,
                job_description_interview
            ]
        )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    demo.launch()