import os
from flask import Flask, render_template, request, session
from werkzeug.utils import secure_filename

from rag.ingest import ingest_files
from rag.qa import answer_question

app = Flask(__name__)
app.secret_key = "rag-secret-key"

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/", methods=["GET", "POST"])
def index():

    answer = ""
    question = ""

    if request.method == "POST":

        # -----------------------------
        # MULTIPLE FILE UPLOAD
        # -----------------------------
        if "file" in request.files:

            files = request.files.getlist("file")

            uploaded_files = []
            file_paths = []

            for file in files:

                if file and file.filename != "":

                    filename = secure_filename(
                        file.filename
                    )

                    file_path = os.path.join(
                        UPLOAD_FOLDER,
                        filename
                    )

                    file.save(file_path)

                    uploaded_files.append(
                        filename
                    )

                    file_paths.append(
                        file_path
                    )

            # Store filenames in session
            session["uploaded_files"] = (
                uploaded_files
            )

            # Create vector DB
            if file_paths:
                ingest_files(file_paths)

        # -----------------------------
        # QUESTION ANSWERING
        # -----------------------------
        question = request.form.get(
            "question"
        )

        if question:
            answer = answer_question(
                question
            )

    return render_template(
        "index.html",
        answer=answer,
        question=question,
        uploaded_files=session.get(
            "uploaded_files",
            []
        )
    )


if __name__ == "__main__":
    app.run(debug=True)