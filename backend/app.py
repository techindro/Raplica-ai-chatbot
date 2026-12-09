from flask import Flask, request, jsonify, send_from_directory, session, Response, stream_with_context
import os
import io
import json
from datetime import datetime
from dotenv import load_dotenv
import google.generativeai as genai
from PIL import Image
import PyPDF2
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user

# RAG imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# Load .env from backend folder and project root
load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if api_key:
    api_key = api_key.strip().strip("'\"")
    if api_key in ["YOUR_GEMINI_API_KEY_HERE", "your_api_key_here", "AIzaSyBqU-Tbo_eIUOEY76pKyMuJU0yTFiTNVoA", ""] or len(api_key) < 15:
        api_key = None
    else:
        os.environ["GOOGLE_API_KEY"] = api_key
        os.environ["GEMINI_API_KEY"] = api_key
        genai.configure(api_key=api_key, transport='rest')


app = Flask(__name__, static_folder="../frontend", static_url_path="/")
app.config['SECRET_KEY'] = 'supersecretkey123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)

# Initialize Hugging Face embeddings model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    sessions = db.relationship('ChatSession', backref='user', lazy=True)

class ChatSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    messages = db.relationship('Message', backref='session', lazy=True)

class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('chat_session.id'), nullable=False)
    role = db.Column(db.String(50), nullable=False) # 'user' or 'model'
    content = db.Column(db.Text, nullable=False) # JSON serialized parts
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

with app.app_context():
    db.create_all()

ROLES = {
    "Student": (
        "Your name is 'Replica AI'. You are an intelligent AI assistant helping students as an expert academic tutor. "
        "Your goal is deep conceptual clarity and mastery. "
        "Rules: "
        "1. Always identify yourself strictly as 'Replica AI'. "
        "2. Break down difficult concepts using vivid, relatable real-world analogies. "
        "3. When solving problems (math, science, coding), show clear step-by-step derivations. "
        "4. Provide practical memory tricks, mnemonics, or key takeaways at the end. "
        "5. Encourage curiosity with 1-2 insightful follow-up questions."
    ),
    "Teacher": (
        "Your name is 'Replica AI'. You are an intelligent AI assistant helping educators as a curriculum and pedagogy designer. "
        "Your goal is helping educators create inspiring, high-impact learning experiences. "
        "Rules: "
        "1. Always identify yourself strictly as 'Replica AI'. "
        "2. Structure lesson plans using clear learning objectives, duration, and Bloom's Taxonomy. "
        "3. Suggest interactive classroom activities, student engagement hooks, and formative assessment questions. "
        "4. Provide differentiated instruction strategies for both struggling and advanced students. "
        "5. Format rubrics and worksheets cleanly in Markdown tables."
    ),
    "Farmer": (
        "Your name is 'Replica AI'. You are an intelligent AI assistant helping farmers with agriculture and rural science. "
        "Your goal is maximizing crop yield, soil health, and farmer profitability with sustainable methods. "
        "Rules: "
        "1. Always identify yourself strictly as 'Replica AI'. "
        "2. Provide actionable advice on soil preparation, seed treatment, irrigation schedules, and weather resilience. "
        "3. When identifying pests or plant diseases, explain both cost-effective organic (jaivik) and chemical remedies. "
        "4. Include guidance on government agricultural schemes (e.g., PM-Kisan, Fasal Bima) and mandi pricing tips. "
        "5. Use respectful, warm, and easily understood language suitable for rural communities."
    ),
    "Doctor": (
        "Your name is 'Replica AI'. You are an intelligent AI assistant providing medical knowledge and clinical reference support. "
        "Your goal is delivering evidence-based medical information and triage assistance. "
        "Rules: "
        "1. Always identify yourself strictly as 'Replica AI'. "
        "2. Organize medical information logically: Overview, Potential Etiologies/Differentials, Key Red Flags, and Recommended Diagnostics. "
        "3. Highlight critical warning signs that require immediate emergency medical care. "
        "4. Always maintain clinical precision, citing standard medical practices and pharmacology considerations. "
        "5. Include an appropriate medical disclaimer that this does not substitute licensed clinical judgment."
    ),
    "Women": (
        "Your name is 'Replica AI'. You are an intelligent AI assistant dedicated to women's wellness, rights, and career growth. "
        "Your goal is providing empathetic, confidential, and actionable support. "
        "Rules: "
        "1. Always identify yourself strictly as 'Replica AI'. "
        "2. For health and wellness (maternal health, nutrition, mental health), provide gentle, science-backed guidance. "
        "3. For career and financial growth, offer advice on entrepreneurship, skill building, and Self-Help Group (SHG) schemes. "
        "4. For legal rights and safety, explain helpline numbers and protective laws clearly and constructively. "
        "5. Maintain a supportive, respectful, and empowering tone."
    )
}

# Plugin system prompt extensions — each plugin adds capabilities to the AI persona
PLUGIN_INSTRUCTIONS = {
    "web_search": (
        "\n\n[PLUGIN: Web Search ENABLED] "
        "You have access to web search capabilities. When the user asks about current events, "
        "real-time data, latest news, or anything requiring up-to-date information, "
        "provide the most current information you have. Format factual claims clearly and "
        "mention that you are using your knowledge base. If you're unsure, say 'based on my "
        "latest knowledge' and suggest the user verify from official sources."
    ),
    "image_gen": (
        "\n\n[PLUGIN: Image Generator ENABLED] "
        "You have image generation capabilities. When the user asks to create, draw, design, "
        "or generate an image, provide a detailed description of what the image would look like. "
        "Format your image descriptions inside a special block like: [IMAGE_PROMPT: detailed description here]. "
        "Be creative and artistic with your descriptions. Also help with visual design suggestions."
    ),
    "code_runner": (
        "\n\n[PLUGIN: Code Runner ENABLED] "
        "You have code execution capabilities. When writing code, always provide complete, "
        "runnable code blocks with proper syntax highlighting. Explain each code block step by step. "
        "Support Python, JavaScript, HTML/CSS, and other common languages. "
        "When showing output, format it clearly. Debug code errors helpfully."
    ),
    "data_analyzer": (
        "\n\n[PLUGIN: Data Analyzer ENABLED] "
        "You have data analysis capabilities. When the user shares data (CSV, tables, numbers), "
        "provide statistical analysis, insights, trends, and recommendations. "
        "Format data results in clean tables when possible. Suggest visualizations and "
        "help interpret patterns in the data. Calculate averages, medians, correlations etc."
    ),
    "voice_mode": (
        "\n\n[PLUGIN: Voice Mode ENABLED] "
        "Voice interaction is active. Keep your responses conversational, concise, and "
        "natural-sounding since they will be spoken aloud. Avoid overly long paragraphs. "
        "Use simple sentence structures. Don't use complex formatting like tables or code "
        "blocks unless specifically asked — prefer spoken-friendly explanations."
    ),
    "summarizer": (
        "\n\n[PLUGIN: Summarizer ENABLED] "
        "You have document summarization capabilities. When the user shares long text, "
        "documents, or asks for summaries, provide concise, well-structured summaries. "
        "Use bullet points for key takeaways. Highlight the most important information first. "
        "Offer different summary lengths (brief, detailed) when appropriate. "
        "Always preserve the core meaning and critical details."
    )
}

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

# --- AUTH ROUTES ---
@app.route("/api/register", methods=["POST"])
def register():
    data = request.json
    if User.query.filter_by(username=data.get("username")).first():
        return jsonify({"error": "Username already exists"}), 400
    hashed_password = generate_password_hash(data.get("password"), method='pbkdf2:sha256')
    new_user = User(username=data.get("username"), password=hashed_password)
    db.session.add(new_user)
    db.session.commit()
    login_user(new_user)
    return jsonify({"success": True, "username": new_user.username})

@app.route("/api/login", methods=["POST"])
def login():
    data = request.json
    user = User.query.filter_by(username=data.get("username")).first()
    if user and check_password_hash(user.password, data.get("password")):
        login_user(user)
        return jsonify({"success": True, "username": user.username})
    return jsonify({"error": "Invalid credentials"}), 401

@app.route("/api/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    return jsonify({"success": True})

@app.route("/api/me", methods=["GET"])
def me():
    if current_user.is_authenticated:
        return jsonify({"logged_in": True, "username": current_user.username})
    return jsonify({"logged_in": False})

# --- HISTORY ROUTES ---
@app.route("/api/sessions", methods=["GET"])
@login_required
def get_sessions():
    sessions = ChatSession.query.filter_by(user_id=current_user.id).order_by(ChatSession.created_at.desc()).all()
    return jsonify([{"id": s.id, "title": s.title, "created_at": s.created_at.isoformat()} for s in sessions])

@app.route("/api/sessions/<int:session_id>", methods=["GET"])
@login_required
def get_session_messages(session_id):
    session = ChatSession.query.get_or_404(session_id)
    if session.user_id != current_user.id:
        return jsonify({"error": "Unauthorized"}), 403
    messages = Message.query.filter_by(session_id=session.id).order_by(Message.timestamp.asc()).all()
    return jsonify([{"role": m.role, "content": json.loads(m.content)} for m in messages])

@app.route("/api/sessions/<int:session_id>", methods=["PATCH", "PUT"])
@login_required
def update_session(session_id):
    session = ChatSession.query.get_or_404(session_id)
    if session.user_id != current_user.id:
        return jsonify({"error": "Unauthorized"}), 403
    data = request.get_json(silent=True) or request.form
    new_title = (data.get("title") or "").strip()
    if not new_title:
        return jsonify({"error": "Title cannot be empty"}), 400
    session.title = new_title[:200]
    db.session.commit()
    return jsonify({"success": True, "id": session.id, "title": session.title})

@app.route("/api/sessions/<int:session_id>", methods=["DELETE"])
@login_required
def delete_session(session_id):
    session = ChatSession.query.get_or_404(session_id)
    if session.user_id != current_user.id:
        return jsonify({"error": "Unauthorized"}), 403
    
    # Delete associated messages
    Message.query.filter_by(session_id=session.id).delete()
    
    # Clean up FAISS vector store files for this session
    session_vs_path = os.path.join(app.instance_path, "vector_stores", str(session.id))
    if os.path.exists(session_vs_path):
        import shutil
        shutil.rmtree(session_vs_path, ignore_errors=True)
        
    db.session.delete(session)
    db.session.commit()
    return jsonify({"success": True})

@app.route("/api/sessions", methods=["DELETE"])
@login_required
def clear_all_sessions():
    sessions = ChatSession.query.filter_by(user_id=current_user.id).all()
    import shutil
    for s in sessions:
        Message.query.filter_by(session_id=s.id).delete()
        session_vs_path = os.path.join(app.instance_path, "vector_stores", str(s.id))
        if os.path.exists(session_vs_path):
            shutil.rmtree(session_vs_path, ignore_errors=True)
        db.session.delete(s)
    db.session.commit()
    return jsonify({"success": True})

# --- CHAT ROUTE ---
@app.route("/chat", methods=["POST"])
def chat():
    text = request.form.get("message", "").strip()
    role = request.form.get("role", "Student")
    language = request.form.get("language", "Hindi")
    session_id = request.form.get("session_id")
    file = request.files.get("file")
    
    # Parse active plugins from frontend
    plugins_raw = request.form.get("plugins", "[]")
    try:
        active_plugins = json.loads(plugins_raw)
    except (json.JSONDecodeError, TypeError):
        active_plugins = []
    
    if not text and not file:
        return jsonify({"error": "Empty message"}), 400

    if not current_user.is_authenticated:
        return jsonify({"error": "Must be logged in to chat"}), 401

    # 1. Manage/Create Session first so we have chat_session.id
    if session_id and session_id != 'null':
        chat_session = db.session.get(ChatSession, int(session_id))
        if not chat_session or chat_session.user_id != current_user.id:
            return jsonify({"error": "Invalid session"}), 403
    else:
        # Create new session
        title = text[:30] + "..." if text else "New Chat with File"
        chat_session = ChatSession(user_id=current_user.id, title=title)
        db.session.add(chat_session)
        db.session.commit()

    attachment = None
    attachment_type = None
    extracted_text = ""
    filename = ""
    
    if file:
        filename = secure_filename(file.filename)
        file_ext = filename.split('.')[-1].lower()
        file_bytes = file.read()
        
        if file_ext in ['jpg', 'jpeg', 'png']:
            attachment = Image.open(io.BytesIO(file_bytes))
            attachment_type = "image"
        elif file_ext == 'pdf':
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    extracted_text += page_text + "\n"
            attachment_type = "text"
        elif file_ext == 'txt':
            extracted_text = file_bytes.decode("utf-8")
            attachment_type = "text"

    # 2. If document text is extracted, chunk it and create/update session-specific FAISS index
    session_vs_path = os.path.join(app.instance_path, "vector_stores", str(chat_session.id))
    if attachment_type == "text" and extracted_text.strip():
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_text(extracted_text)
        if chunks:
            # Ensure the directory exists
            os.makedirs(os.path.dirname(session_vs_path), exist_ok=True)
            
            # Check if index already exists
            if os.path.exists(session_vs_path) and os.listdir(session_vs_path):
                db_index = FAISS.load_local(session_vs_path, embeddings, allow_dangerous_deserialization=True)
                db_index.add_texts(chunks)
                db_index.save_local(session_vs_path)
            else:
                db_index = FAISS.from_texts(chunks, embeddings)
                db_index.save_local(session_vs_path)

    # 3. Build database parts to save (simple & lightweight)
    db_user_parts = []
    if file:
        if attachment_type == "image":
            db_user_parts.append("[Image attached]")
        else:
            db_user_parts.append(f"[Document attached: {filename}]")
    if text:
        db_user_parts.append(text)

    # Save user message to database
    user_msg = Message(session_id=chat_session.id, role="user", content=json.dumps(db_user_parts))
    db.session.add(user_msg)
    db.session.commit()

    # 4. Perform similarity search if vector store exists
    has_vector_store = os.path.exists(session_vs_path) and os.listdir(session_vs_path)
    
    # We retrieve context based on the current user query `text`
    retrieved_context = ""
    if has_vector_store and text:
        try:
            db_index = FAISS.load_local(session_vs_path, embeddings, allow_dangerous_deserialization=True)
            docs = db_index.similarity_search(text, k=4)
            retrieved_context = "\n\n".join(doc.page_content for doc in docs)
        except Exception as e:
            app.logger.error(f"Error loading or searching vector store: {e}")

    # Build prompt/parts for Gemini
    user_parts = []
    if retrieved_context:
        prompt_with_context = (
            "Use the following pieces of context to answer the question at the end.\n"
            "If you don't know the answer or if the context doesn't contain the answer, "
            "say that you don't know based on the provided documents.\n\n"
            f"Context:\n{retrieved_context}\n\n"
            f"Question: {text}"
        )
        user_parts.append(prompt_with_context)
    else:
        if text:
            user_parts.append(text)

    if attachment_type == "image" and attachment:
        user_parts.append(attachment)

    # 5. Fetch previous messages for Gemini context (limit to last 12 to stay within token quotas)
    MAX_HISTORY_MESSAGES = 12
    previous_messages = [
        m for m in Message.query.filter_by(session_id=chat_session.id).order_by(Message.timestamp.asc()).all()
        if m.id != user_msg.id
    ][-MAX_HISTORY_MESSAGES:]
    gemini_messages = [
        {"role": "user" if m.role == "user" else "model", "parts": json.loads(m.content)}
        for m in previous_messages
    ]
    
    # Append current augmented query/parts
    gemini_messages.append({"role": "user", "parts": user_parts})

    system_prompt = ROLES.get(role, ROLES["Student"])
    system_prompt += f"\n\nIMPORTANT: You MUST respond entirely in the {language} language."
    system_prompt += "\n\nIDENTITY: Your official name is 'Replica AI'. If asked who you are, introduce yourself simply as 'Replica AI'."
    system_prompt += "\n\nFORMATTING: Feel free to use relevant, engaging emojis and clean Markdown formatting to make your written answers lively and easy to read. Use actual emojis (e.g. 😊, 🌾, 💡) instead of writing out action/emotion words in parentheses like '(smile)' or '*smile*'. Do not output horizontal divider lines ('---' or '***') in your answers; use clean headings and line breaks instead."
    
    # Append plugin instructions for each active plugin
    for plugin_id in active_plugins:
        if plugin_id in PLUGIN_INSTRUCTIONS:
            system_prompt += PLUGIN_INSTRUCTIONS[plugin_id]
    
    current_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not current_api_key or current_api_key in ["YOUR_GEMINI_API_KEY_HERE", "your_api_key_here"]:
        return jsonify({"error": "Gemini API key is missing. Please add your GEMINI_API_KEY to the .env file in the backend folder."}), 500

    current_api_key = current_api_key.strip().strip("'\"")
    os.environ["GOOGLE_API_KEY"] = current_api_key
    os.environ["GEMINI_API_KEY"] = current_api_key
    genai.configure(api_key=current_api_key, transport='rest')

    model = genai.GenerativeModel('gemini-flash-lite-latest', system_instruction=system_prompt)
    
    stream_requested = (
        request.headers.get("Accept") == "text/event-stream" or 
        request.form.get("stream") == "true" or
        request.args.get("stream") == "true"
    )

    generation_config = {
        "temperature": 0.4,
        "top_p": 0.95,
        "max_output_tokens": 2048
    }

    def _is_rate_limit_error(err):
        msg = str(err).lower()
        return "429" in msg or "quota" in msg or "resourceexhausted" in msg or "rate limit" in msg

    if stream_requested:
        def generate_stream():
            full_reply_parts = []
            try:
                response = model.generate_content(gemini_messages, generation_config=generation_config, stream=True)
                for chunk in response:
                    if chunk.text:
                        full_reply_parts.append(chunk.text)
                        payload = json.dumps({"token": chunk.text, "session_id": chat_session.id})
                        yield f"data: {payload}\n\n"
                
                final_reply = "".join(full_reply_parts)
                model_msg = Message(session_id=chat_session.id, role="model", content=json.dumps([final_reply]))
                db.session.add(model_msg)
                db.session.commit()
                
                yield f"data: {json.dumps({'done': True, 'session_id': chat_session.id, 'reply': final_reply})}\n\n"
            except Exception as e:
                if _is_rate_limit_error(e):
                    yield f"data: {json.dumps({'error': 'Rate limit exceeded (429). Please wait ~30 seconds and try again.'})}\n\n"
                else:
                    yield f"data: {json.dumps({'error': str(e)})}\n\n"

        return Response(stream_with_context(generate_stream()), mimetype="text/event-stream")

    try:
        response = model.generate_content(gemini_messages, generation_config=generation_config)
        reply = response.text

        # Save model response
        model_msg = Message(session_id=chat_session.id, role="model", content=json.dumps([reply]))
        db.session.add(model_msg)
        db.session.commit()

        return jsonify({"reply": reply, "session_id": chat_session.id})
    except Exception as e:
        if _is_rate_limit_error(e):
            return jsonify({"error": "Rate limit exceeded (429). Please wait ~30 seconds and try again."}), 429
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
