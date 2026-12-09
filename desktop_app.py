import sys
import sqlite3
import json
import uuid
import html
import math
import re
from PySide6.QtWidgets import QDialog, QSplitter
from PySide6.QtCore import Qt, QPointF
from pathlib import Path
from app_paths import APP_DATA_DIR, migrate_legacy_data

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QTextEdit, QLineEdit, QListWidget,
    QFileDialog, QFrame, QMessageBox, QInputDialog,
    QListWidgetItem
)
from PySide6.QtGui import QTextCursor, QPainter, QPen, QColor, QRadialGradient, QLinearGradient, QPainterPath, QFont
from PySide6.QtGui import QTextCursor, QPainter, QPen, QColor, QRadialGradient
from PySide6.QtCore import (
    Qt, QThread, Signal, QTimer,
    QPropertyAnimation, QEasingCurve, QRectF
)
from PySide6.QtWidgets import QGraphicsOpacityEffect

from rag_pipeline import (
    process_pdfs,
    search_pdf,
    save_index,
    load_index
)

from llm import generate_answer, build_search_query


migrate_legacy_data()
DB_PATH = str(APP_DATA_DIR / "chat_history.db")


# ================= DATABASE =================

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():

    with get_db() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)


def create_conversation():

    chat_id = str(uuid.uuid4())

    with get_db() as conn:
        conn.execute(
            "INSERT INTO conversations (id, title) VALUES (?, ?)",
            (chat_id, "New Chat")
        )

    return chat_id


def get_conversations():

    with get_db() as conn:
        return conn.execute("""
            SELECT id, title
            FROM conversations
            ORDER BY created_at DESC, rowid DESC
        """).fetchall()


def get_messages(chat_id):

    with get_db() as conn:

        rows = conn.execute("""
            SELECT role, content, sources
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id
        """, (chat_id,)).fetchall()

    return [
        {
            "role": role,
            "content": content,
            "sources": json.loads(sources) if sources else []
        }
        for role, content, sources in rows
    ]


def save_message(chat_id, role, content, sources=None):

    with get_db() as conn:

        conn.execute("""
            INSERT INTO messages
            (conversation_id, role, content, sources)
            VALUES (?, ?, ?, ?)
        """, (
            chat_id,
            role,
            content,
            json.dumps(sources or [], ensure_ascii=False)
        ))


def update_chat_title(chat_id, title):

    with get_db() as conn:

        conn.execute("""
            UPDATE conversations
            SET title = ?
            WHERE id = ?
        """, (title[:45], chat_id))


def delete_conversation(chat_id):

    with get_db() as conn:

        conn.execute(
            "DELETE FROM conversations WHERE id = ?",
            (chat_id,)
        )
        
def _normalize_question(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return cleaned


def init_saved_answers_table():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS saved_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT,
                question TEXT NOT NULL,
                normalized_question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_answer_to_archive(conversation_id: str, question: str, answer: str, sources=None):
    if not question.strip() or not answer.strip():
        return
    init_saved_answers_table()
    norm_q = _normalize_question(question)
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO saved_answers
                (conversation_id, question, normalized_question, answer, sources)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                question.strip(),
                norm_q,
                answer.strip(),
                json.dumps(sources or [], ensure_ascii=False),
            ),
        )


def get_saved_answers(search_query: str = ""):
    init_saved_answers_table()
    q = f"%{search_query.strip()}%"
    with get_db() as conn:
        if search_query.strip():
            rows = conn.execute(
                """
                SELECT id, conversation_id, question, answer, sources, created_at
                FROM saved_answers
                WHERE question LIKE ? OR answer LIKE ?
                ORDER BY created_at DESC, id DESC
                """,
                (q, q),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, conversation_id, question, answer, sources, created_at
                FROM saved_answers
                ORDER BY created_at DESC, id DESC
                """
            ).fetchall()

    return [
        {
            "id": r[0],
            "conversation_id": r[1],
            "question": r[2],
            "answer": r[3],
            "sources": json.loads(r[4]) if r[4] else [],
            "created_at": r[5],
        }
        for r in rows
    ]


def find_matching_saved_answer(question: str):
    init_saved_answers_table()
    norm_q = _normalize_question(question)
    if not norm_q:
        return None
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT id, conversation_id, question, answer, sources, created_at
            FROM saved_answers
            WHERE normalized_question = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (norm_q,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "conversation_id": row[1],
        "question": row[2],
        "answer": row[3],
        "sources": json.loads(row[4]) if row[4] else [],
        "created_at": row[5],
    }


def delete_saved_answer(answer_id: int):
    init_saved_answers_table()
    with get_db() as conn:
        conn.execute("DELETE FROM saved_answers WHERE id = ?", (answer_id,))

class SavedAnswersDialog(QDialog):
    use_in_chat = Signal(str, str, list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Saved Answers Archive")
        self.resize(920, 580)
        self._items = []
        self._build_ui()
        self._load_items()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search saved questions or answers...")
        self.search_box.textChanged.connect(self._load_items)
        layout.addWidget(self.search_box)

        splitter = QSplitter(Qt.Horizontal)

        self.list_widget = QListWidget()
        self.list_widget.currentRowChanged.connect(self._on_select)
        splitter.addWidget(self.list_widget)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self.preview_box = QTextEdit()
        self.preview_box.setReadOnly(True)
        right_layout.addWidget(self.preview_box, 1)

        btns_layout = QHBoxLayout()
        self.use_btn = QPushButton("Reuse in Current Chat")
        self.use_btn.setObjectName("primaryButton")
        self.use_btn.clicked.connect(self._on_reuse)

        self.copy_btn = QPushButton("Copy Answer")
        self.copy_btn.clicked.connect(self._on_copy)

        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("dangerButton")
        self.delete_btn.clicked.connect(self._on_delete)

        btns_layout.addWidget(self.use_btn)
        btns_layout.addWidget(self.copy_btn)
        btns_layout.addWidget(self.delete_btn)
        right_layout.addLayout(btns_layout)

        splitter.addWidget(right_panel)
        splitter.setSizes([340, 560])
        layout.addWidget(splitter, 1)

    def _load_items(self):
        self._items = get_saved_answers(self.search_box.text())
        self.list_widget.clear()
        for item in self._items:
            label = f"{item['question']}\n({item['created_at']})"
            self.list_widget.addItem(label)
        if self._items:
            self.list_widget.setCurrentRow(0)
        else:
            self.preview_box.clear()

    def _current_item(self):
        row = self.list_widget.currentRow()
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def _on_select(self, row: int):
        item = self._current_item()
        if not item:
            self.preview_box.clear()
            return
        sources_text = ""
        if item["sources"]:
            refs = [f"- {s.get('source', 'Document')} (Page {s.get('page', '?')})" for s in item["sources"]]
            sources_text = "\n\nReferences:\n" + "\n".join(refs)
        self.preview_box.setPlainText(
            f"Question:\n{item['question']}\n\nAnswer:\n{item['answer']}{sources_text}"
        )

    def _on_reuse(self):
        item = self._current_item()
        if not item:
            return
        self.use_in_chat.emit(item["question"], item["answer"], item["sources"])
        self.accept()

    def _on_copy(self):
        item = self._current_item()
        if not item:
            return
        QApplication.clipboard().setText(item["answer"])
        QMessageBox.information(self, "Copied", "Answer copied to clipboard.")

    def _on_delete(self):
        item = self._current_item()
        if not item:
            return
        delete_saved_answer(item["id"])
        self._load_items()
# ================= PDF WORKER =================

class PDFWorker(QThread):

    success = Signal(int)
    error = Signal(str)

    def __init__(self, files, existing_chunks=None):
        super().__init__()
        self.files = files
        self.existing_chunks = list(existing_chunks or [])

    def run(self):
        try:
            index, chunks = process_pdfs(self.files, self.existing_chunks)

            save_index(index, chunks)

            self.success.emit(len(chunks))

        except Exception as e:

            self.error.emit(str(e))


# ================= ANSWER WORKER =================

class AnswerWorker(QThread):

    success = Signal(dict)
    error = Signal(str)

    def __init__(self, question, history, index, chunks):

        super().__init__()

        self.question = question
        self.history = history
        self.index = index
        self.chunks = chunks

    def run(self):

        try:

            search_query = build_search_query(
                self.question,
                self.history
            )

            results = search_pdf(
                search_query,
                self.index,
                self.chunks
            )

            response = generate_answer(
                self.question,
                results,
                chat_history=self.history
            )

            self.success.emit(response)

        except Exception as e:

            self.error.emit(str(e))

class AINeuralCore(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.phase = 0.0
        self.active = False
        self.setMinimumSize(110, 90)
        self.setMaximumHeight(125)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.animate)
        self.timer.start(30)

    def set_active(self, active):
        self.active = bool(active)
        self.update()

    def animate(self):
        self.phase = (self.phase + (0.12 if self.active else 0.045)) % (2 * math.pi)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        cx, cy = self.width() / 2, self.height() / 2
        radius = min(self.width() * 0.25, self.height() * 0.34)
        pulse = 1.0 + (0.08 if self.active else 0.025) * math.sin(self.phase * 2)
        radius *= pulse
        glow = QRadialGradient(QPointF(cx, cy), radius * 2.2)
        glow.setColorAt(0, QColor(56, 189, 248, 95 if self.active else 55))
        glow.setColorAt(1, QColor(15, 23, 42, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(QPointF(cx, cy), radius * 2.2, radius * 2.2)
        painter.setBrush(QColor(14, 165, 233))
        painter.setPen(QPen(QColor(186, 230, 253), 2))
        painter.drawEllipse(QPointF(cx, cy), radius, radius)
        painter.setPen(QPen(QColor(224, 242, 254), 2))
        painter.drawLine(int(cx - radius * 0.62), int(cy), int(cx - radius * 0.2), int(cy))
        painter.drawLine(int(cx - radius * 0.2), int(cy), int(cx), int(cy - radius * 0.48))
        painter.drawLine(int(cx), int(cy - radius * 0.48), int(cx + radius * 0.2), int(cy + radius * 0.35))
        painter.drawLine(int(cx + radius * 0.2), int(cy + radius * 0.35), int(cx + radius * 0.62), int(cy + radius * 0.35))
        painter.end()


class ThinkingIndicator(QLabel):
    def __init__(self, parent=None):
        super().__init__("Thinking… searching your documents", parent)
        self.setFixedHeight(28)
        self.setStyleSheet("color: #7dd3fc; padding-left: 8px;")
        self.hide()

    def start(self):
        self.show()

    def stop(self):
        self.hide()


class AnimatedMedicalLogo(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.phase = 0.0
        self.active = False
        self.setMinimumSize(115, 95)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.animate)
        self.timer.start(35)

    def animate(self):
        self.phase = (self.phase + 0.09) % (2 * math.pi)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        cx, cy = self.width() / 2, self.height() / 2
        radius = min(self.width(), self.height()) * 0.22

        # A soft light pulse appears every few seconds.
        glow_strength = max(0.0, math.sin(self.phase * 0.5)) ** 10
        glow = QRadialGradient(QPointF(cx, cy), radius * 3.2)
        glow.setColorAt(0.0, QColor(56, 189, 248, int(105 * glow_strength)))
        glow.setColorAt(0.48, QColor(14, 165, 233, int(42 * glow_strength)))
        glow.setColorAt(1.0, QColor(14, 165, 233, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(QPointF(cx, cy), radius * 3.2, radius * 3.2)

        scale = 1 + 0.035 * math.sin(self.phase)
        painter.save()
        painter.translate(cx, cy)
        painter.scale(scale, scale)
        path = QPainterPath()
        path.moveTo(0, radius * 1.15)
        path.cubicTo(-radius * 1.7, radius * 0.15, -radius * 1.55, -radius * 1.2, -radius * 0.55, -radius * 1.0)
        path.cubicTo(-radius * 0.15, -radius * 1.0, 0, -radius * 0.55, 0, -radius * 0.35)
        path.cubicTo(0, -radius * 0.55, radius * 0.15, -radius * 1.0, radius * 0.55, -radius * 1.0)
        path.cubicTo(radius * 1.55, -radius * 1.2, radius * 1.7, radius * 0.15, 0, radius * 1.15)
        gradient = QLinearGradient(-radius, -radius, radius, radius)
        gradient.setColorAt(0, QColor(125, 211, 252))
        gradient.setColorAt(1, QColor(29, 78, 216))
        painter.setBrush(gradient)
        painter.setPen(QPen(QColor(186, 230, 253), 1.5))
        painter.drawPath(path)
        painter.setPen(QPen(QColor(240, 249, 255), 2))
        painter.drawLine(int(-radius * 0.65), 0, int(-radius * 0.25), 0)
        painter.drawLine(int(-radius * 0.25), 0, int(-radius * 0.05), int(-radius * 0.4))
        painter.drawLine(int(-radius * 0.05), int(-radius * 0.4), int(radius * 0.18), int(radius * 0.35))
        painter.drawLine(int(radius * 0.18), int(radius * 0.35), int(radius * 0.65), int(radius * 0.35))
        painter.restore()
        painter.end()


class OrbitingTeamLetters(QWidget):
    """Five team initials orbit smoothly around a glowing MedNexus core."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.angle = -math.pi / 2
        self.letters = ("R", "M", "A", "T", "I")
        self.setMinimumHeight(116)
        self.setMaximumHeight(126)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.timer.start(35)

    def advance(self):
        self.angle = (self.angle + 0.012) % (2 * math.pi)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        cx, cy = self.width() / 2, self.height() / 2
        orbit_rx = min(self.width() * 0.39, 112)
        orbit_ry = min(self.height() * 0.36, 43)
        node_radius = 15

        halo = QRadialGradient(QPointF(cx, cy), 58)
        halo.setColorAt(0.0, QColor(14, 165, 233, 48))
        halo.setColorAt(1.0, QColor(14, 165, 233, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(QPointF(cx, cy), 58, 58)

        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(44, 91, 124, 125), 1.2, Qt.DashLine))
        painter.drawEllipse(QPointF(cx, cy), orbit_rx, orbit_ry)

        core = QRadialGradient(QPointF(cx, cy), 22)
        core.setColorAt(0.0, QColor(125, 211, 252, 235))
        core.setColorAt(0.55, QColor(14, 165, 233, 150))
        core.setColorAt(1.0, QColor(14, 165, 233, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(core)
        painter.drawEllipse(QPointF(cx, cy), 22, 22)
        painter.setPen(QColor(218, 242, 255))
        painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
        painter.drawText(QRectF(cx - 28, cy - 6, 56, 12), Qt.AlignCenter, "MNX AI")

        for i, letter in enumerate(self.letters):
            a = self.angle + (2 * math.pi * i / len(self.letters))
            x = cx + orbit_rx * math.cos(a)
            y = cy + orbit_ry * math.sin(a)
            pulse = 0.5 + 0.5 * math.sin(a * 2 + self.angle * 2)
            glow = QRadialGradient(QPointF(x, y), node_radius * 2.2)
            glow.setColorAt(0.0, QColor(56, 189, 248, int(85 + 65 * pulse)))
            glow.setColorAt(1.0, QColor(14, 165, 233, 0))
            painter.setPen(Qt.NoPen)
            painter.setBrush(glow)
            painter.drawEllipse(QPointF(x, y), node_radius * 2.2, node_radius * 2.2)

            node_gradient = QLinearGradient(x - node_radius, y - node_radius,
                                            x + node_radius, y + node_radius)
            node_gradient.setColorAt(0.0, QColor(23, 74, 103))
            node_gradient.setColorAt(1.0, QColor(13, 35, 58))
            painter.setBrush(node_gradient)
            painter.setPen(QPen(QColor(103, 208, 247, 210), 1.2))
            painter.drawEllipse(QPointF(x, y), node_radius, node_radius)
            painter.setPen(QColor(224, 247, 255))
            painter.setFont(QFont("Segoe UI", 10, QFont.Bold))
            painter.drawText(QRectF(x - node_radius, y - node_radius,
                                    node_radius * 2, node_radius * 2),
                             Qt.AlignCenter, letter)
        painter.end()


# ================= MAIN APPLICATION =================

class MedicalAssistant(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle("MedNexus AI")

        self.resize(1250, 800)

        self.index = None
        self.chunks = []
        self.active_chat_id = None

        self.pdf_worker = None
        self.answer_worker = None

        migrate_legacy_data()
        init_db()
        init_saved_answers_table()
        self.load_saved_index()
        self.create_ui()

        conversations = get_conversations()
        self.active_chat_id = conversations[0][0] if conversations else create_conversation()
        self.refresh_chat_list()
        self.display_chat()
        self.refresh_document_list()
    def open_saved_answers(self):
        dialog = SavedAnswersDialog(self)
        dialog.use_in_chat.connect(self.reuse_saved_answer)
        dialog.exec()
         
    def reuse_saved_answer(self, question, answer, sources):
     if not self.active_chat_id:
        return
     save_message(self.active_chat_id, "user", question)
     save_message(self.active_chat_id, "assistant", answer, sources)
     save_answer_to_archive(self.active_chat_id, question, answer, sources)
     self.display_chat()

    # ================= LOAD INDEX =================

    def load_saved_index(self):

        try:

            self.index, self.chunks = load_index()

        except Exception as e:

            self.index = None
            self.chunks = []

            print("Index loading error:", e)

    # ================= DESIGN =================

    def create_ui(self):

        self.setMinimumSize(1050, 700)

        self.setStyleSheet("""
            QMainWindow {
                background: #080d18;
            }

            QWidget {
                color: #e5edf8;
                font-family: "Segoe UI";
                font-size: 13px;
            }

            QFrame#sidebar {
                background: #0d1525;
                border-right: 1px solid #1e2b42;
            }

            QFrame#brandCard, QFrame#documentCard, QFrame#teamCard {
                background: #111e32;
                border: 1px solid #20314d;
                border-radius: 16px;
            }

            QFrame#teamCard {
                background: #0f1b2d;
                border: 1px solid #25415b;
            }

            QLabel#teamCaption {
                color: #8294ad;
                font-size: 9px;
                font-weight: 700;
                letter-spacing: 1.5px;
            }

            QLabel#teamInitial {
                color: #b9edff;
                background: #15334a;
                border: 1px solid #28617c;
                border-radius: 12px;
                min-width: 25px;
                max-width: 25px;
                min-height: 27px;
                max-height: 27px;
                font-size: 12px;
                font-weight: 800;
            }

            QLabel#brandTitle {
                color: #7dd3fc;
                font-size: 20px;
                font-weight: 800;
                letter-spacing: 2px;
            }

            QLabel#brandSubtitle {
                color: #8294ad;
                font-size: 9px;
                font-weight: 600;
                letter-spacing: 1.5px;
            }

            QLabel#sectionLabel {
                color: #91a4bf;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 1.4px;
                padding-top: 8px;
            }

            QLabel#pageTitle {
                color: #f1f7ff;
                font-size: 25px;
                font-weight: 750;
            }

            QLabel#pageSubtitle {
                color: #8294ad;
                font-size: 12px;
            }

            QLabel#statusLabel {
                color: #7dd3fc;
                background: #10263a;
                border: 1px solid #1e4965;
                border-radius: 10px;
                padding: 7px 12px;
                font-size: 11px;
                font-weight: 600;
            }

            QPushButton {
                background: #17263d;
                color: #dce9f8;
                border: 1px solid #2a3c58;
                border-radius: 10px;
                padding: 10px 13px;
                font-weight: 600;
                text-align: left;
            }

            QPushButton:hover {
                background: #203653;
                border: 1px solid #3b82a8;
            }

            QPushButton:pressed {
                background: #122238;
            }

            QPushButton:disabled {
                background: #172235;
                color: #60718a;
                border-color: #243147;
            }

            QPushButton#primaryButton {
                background: #087eaa;
                color: white;
                border: 1px solid #159bc9;
                padding: 12px 22px;
                font-weight: 700;
            }

            QPushButton#primaryButton:hover {
                background: #0a96c7;
            }

            QPushButton#sendButton {
                background: #087eaa;
                color: white;
                border: none;
                border-radius: 12px;
                padding: 12px 22px;
                font-weight: 700;
            }

            QPushButton#sendButton:hover {
                background: #0a96c7;
            }

            QPushButton#dangerButton:hover {
                background: #492433;
                border-color: #9f4560;
            }

            QListWidget {
                background: transparent;
                border: none;
                outline: none;
                padding: 2px;
            }

            QListWidget::item {
                color: #aebed2;
                background: transparent;
                border-radius: 9px;
                padding: 11px 10px;
                margin: 2px 0;
            }

            QListWidget::item:hover {
                background: #17263d;
                color: #f1f7ff;
            }

            QListWidget::item:selected {
                background: #16344b;
                color: #8bdcff;
                border: 1px solid #24536d;
            }

            QLineEdit {
                background: #111e32;
                color: #f1f7ff;
                border: 1px solid #2a3c58;
                border-radius: 12px;
                padding: 14px 16px;
                selection-background-color: #087eaa;
            }

            QLineEdit:focus {
                border: 1px solid #159bc9;
                background: #13233a;
            }

            QTextEdit {
                background: #0b1322;
                color: #e5edf8;
                border: 1px solid #1c2b42;
                border-radius: 16px;
                padding: 18px;
                selection-background-color: #155477;
            }

            QScrollBar:vertical {
                background: #0b1322;
                width: 8px;
                margin: 4px 2px;
                border-radius: 4px;
            }

            QScrollBar::handle:vertical {
                background: #2a4563;
                min-height: 28px;
                border-radius: 4px;
            }

            QScrollBar::handle:vertical:hover {
                background: #3b668b;
            }

            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0;
            }
        """)

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # SIDEBAR
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(285)

        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(18, 20, 18, 18)
        sidebar_layout.setSpacing(11)

        brand_card = QFrame()
        brand_card.setObjectName("brandCard")
        brand_layout = QVBoxLayout(brand_card)
        brand_layout.setContentsMargins(12, 15, 12, 15)
        brand_layout.setSpacing(5)

        logo = AnimatedMedicalLogo()
        brand_layout.addWidget(logo, 0, Qt.AlignHCenter)

        title = QLabel("MEDNEXUS AI")
        title.setObjectName("brandTitle")
        title.setAlignment(Qt.AlignCenter)
        brand_layout.addWidget(title)

        subtitle = QLabel("MEDICAL KNOWLEDGE  •  AI")
        subtitle.setObjectName("brandSubtitle")
        subtitle.setAlignment(Qt.AlignCenter)
        brand_layout.addWidget(subtitle)

        sidebar_layout.addWidget(brand_card)

        new_chat = QPushButton("＋   New conversation")
        new_chat.setObjectName("primaryButton")
        new_chat.clicked.connect(self.new_chat)
        sidebar_layout.addWidget(new_chat)

        history_label = QLabel("YOUR CONVERSATIONS")
        history_label.setObjectName("sectionLabel")
        sidebar_layout.addWidget(history_label)

        self.chat_list = QListWidget()
        self.chat_list.currentItemChanged.connect(self.select_chat)
        sidebar_layout.addWidget(self.chat_list, 1)

        rename_button = QPushButton("✎   Rename conversation")
        rename_button.clicked.connect(self.rename_chat)
        sidebar_layout.addWidget(rename_button)

        delete_button = QPushButton("⌫   Delete conversation")
        delete_button.setObjectName("dangerButton")
        delete_button.clicked.connect(self.remove_chat)
        sidebar_layout.addWidget(delete_button)

        documents_label = QLabel("KNOWLEDGE BASE")
        documents_label.setObjectName("sectionLabel")
        sidebar_layout.addWidget(documents_label)

        document_card = QFrame()
        document_card.setObjectName("documentCard")
        document_layout = QVBoxLayout(document_card)
        document_layout.setContentsMargins(12, 12, 12, 12)
        document_layout.setSpacing(8)

        upload_button = QPushButton("＋   Import medical PDFs")
        upload_button.setObjectName("primaryButton")
        upload_button.clicked.connect(self.upload_pdf)
        document_layout.addWidget(upload_button)

        self.document_list = QListWidget()
        self.document_list.setObjectName("documentList")
        self.document_list.setMinimumHeight(70)
        self.document_list.setMaximumHeight(155)
        self.document_list.setToolTip("Medical PDF files currently indexed")
        document_layout.addWidget(self.document_list)

        self.document_status = QLabel("No medical documents loaded")
        self.document_status.setWordWrap(True)
        self.document_status.setStyleSheet(
            "color: #8fa4bd; font-size: 11px; padding: 3px;"
        )
        document_layout.addWidget(self.document_status)

        sidebar_layout.addWidget(document_card)

        # A small monogram tribute to the six project teammates.
        team_card = QFrame()
        team_card.setObjectName("teamCard")
        team_layout = QVBoxLayout(team_card)
        team_layout.setContentsMargins(9, 8, 9, 8)
        team_layout.setSpacing(4)

        team_caption = QLabel("THE MINDS BEHIND MEDNEXUS")
        team_caption.setObjectName("teamCaption")
        team_caption.setAlignment(Qt.AlignCenter)
        team_layout.addWidget(team_caption)

        team_orbit = OrbitingTeamLetters()
        team_layout.addWidget(team_orbit)
        sidebar_layout.addWidget(team_card)

        # MAIN CHAT AREA
        chat_area = QWidget()
        chat_area.setStyleSheet("background: #080d18;")
        chat_layout = QVBoxLayout(chat_area)
        chat_layout.setContentsMargins(28, 24, 28, 24)
        chat_layout.setSpacing(14)

        header_layout = QHBoxLayout()
        header_text_layout = QVBoxLayout()
        header_text_layout.setSpacing(4)

        header = QLabel("MedNexus AI Assistant")
        header.setObjectName("pageTitle")
        header_text_layout.addWidget(header)

        header_subtitle = QLabel(
            "Ask questions and explore information in your medical documents"
        )
        header_subtitle.setObjectName("pageSubtitle")
        header_text_layout.addWidget(header_subtitle)

        header_layout.addLayout(header_text_layout)
        header_layout.addStretch()

        self.status_label = QLabel("●  READY")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(self.status_label, 0, Qt.AlignVCenter)

        chat_layout.addLayout(header_layout)

        separator = QFrame()
        separator.setFixedHeight(1)
        separator.setStyleSheet("background: #1c2b42; border: none;")
        chat_layout.addWidget(separator)

        self.ai_core = AINeuralCore()
        chat_layout.addWidget(self.ai_core)

        self.thinking_indicator = ThinkingIndicator()
        chat_layout.addWidget(self.thinking_indicator)

        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setAcceptRichText(True)
        self.chat_display.setPlaceholderText(
            "Your conversation will appear here..."
        )

        self.chat_opacity = QGraphicsOpacityEffect(self.chat_display)
        self.chat_display.setGraphicsEffect(self.chat_opacity)
        self.chat_opacity.setOpacity(1.0)

        chat_layout.addWidget(self.chat_display, 1)

        # MESSAGE COMPOSER
        composer_layout = QHBoxLayout()
        composer_layout.setSpacing(10)

        self.question_input = QLineEdit()
        self.question_input.setMinimumHeight(50)
        self.question_input.setPlaceholderText(
            "Ask something about your medical documents..."
        )
        self.question_input.returnPressed.connect(self.send_message)
        composer_layout.addWidget(self.question_input, 1)

        self.send_button = QPushButton("Send  ➤")
        self.send_button.setObjectName("sendButton")
        self.send_button.setMinimumHeight(50)
        self.send_button.setMinimumWidth(112)
        self.send_button.clicked.connect(self.send_message)
        composer_layout.addWidget(self.send_button)

        chat_layout.addLayout(composer_layout)

        footer = QLabel(
            "MedicalRAG retrieves information from your uploaded documents. "
            "Always verify important medical decisions with a qualified clinician."
        )
        footer.setStyleSheet(
            "color: #647791; font-size: 10px; padding-left: 3px;"
        )
        footer.setWordWrap(True)
        chat_layout.addWidget(footer)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(chat_area, 1)

        self.refresh_document_list()

    # ================= DOCUMENT LIST =================

    def refresh_document_list(self):

        if not hasattr(self, "document_list"):
            return

        self.document_list.clear()

        documents = sorted({
            str(chunk.get("source", "")).strip()
            for chunk in self.chunks
            if isinstance(chunk, dict) and str(chunk.get("source", "")).strip()
        }, key=lambda name: Path(name).name.lower())

        for source in documents:
            filename = Path(source).name or source
            item = QListWidgetItem("📄  " + filename)
            item.setToolTip(source)
            self.document_list.addItem(item)

        if documents:
            self.document_status.setText(
                f"{len(documents)} medical PDF(s) · {len(self.chunks)} text chunks"
            )
        else:
            self.document_status.setText("No medical documents loaded")

    # ================= CHAT HISTORY =================

    def refresh_chat_list(self):

        self.chat_list.blockSignals(True)

        self.chat_list.clear()

        conversations = get_conversations()

        for chat_id, title in conversations:

            item = QListWidgetItem(title)
            item.setData(Qt.UserRole, chat_id)

            self.chat_list.addItem(item)

            if chat_id == self.active_chat_id:
                self.chat_list.setCurrentItem(item)

        self.chat_list.blockSignals(False)

    def select_chat(self, current, previous):

        if current is None:
            return

        chat_id = current.data(Qt.UserRole)

        if chat_id:

            self.active_chat_id = chat_id
            self.display_chat()

    def new_chat(self):

        self.active_chat_id = create_conversation()

        self.refresh_chat_list()
        self.display_chat()

    def rename_chat(self):

        if not self.active_chat_id:
            return

        conversations = get_conversations()

        current_title = next(
            (title for cid, title in conversations
             if cid == self.active_chat_id),
            "New Chat"
        )

        title, ok = QInputDialog.getText(
            self,
            "Rename Chat",
            "Enter new conversation title:",
            text=current_title
        )

        if ok and title.strip():

            update_chat_title(
                self.active_chat_id,
                title.strip()
            )

            self.refresh_chat_list()

    def remove_chat(self):

        if not self.active_chat_id:
            return

        reply = QMessageBox.question(
            self,
            "Delete Chat",
            "Are you sure you want to delete this conversation?",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        delete_conversation(self.active_chat_id)

        conversations = get_conversations()

        if conversations:
            self.active_chat_id = conversations[0][0]
        else:
            self.active_chat_id = create_conversation()

        self.refresh_chat_list()
        self.display_chat()

    # ================= DISPLAY CHAT =================

    def display_chat(self):

        history = get_messages(self.active_chat_id)

        parts = [
            """
            <html><head><meta charset="utf-8">
            <style>
                body {
                    background: #0b1322;
                    color: #e5edf8;
                    font-family: 'Segoe UI', sans-serif;
                    font-size: 14px;
                    line-height: 1.65;
                }
                .message {
                    margin: 10px 0 20px 0;
                    padding: 14px 17px;
                    border-radius: 13px;
                }
                .user {
                    background: #122b43;
                    border: 1px solid #1c4968;
                    margin-left: 70px;
                }
                .assistant {
                    background: #111e32;
                    border: 1px solid #263851;
                    margin-right: 35px;
                }
                .role {
                    font-size: 11px;
                    font-weight: bold;
                    letter-spacing: 1px;
                    margin-bottom: 7px;
                }
                .user .role { color: #7dd3fc; }
                .assistant .role { color: #5ee0b5; }
                .content { color: #e5edf8; }
                .sources {
                    margin-top: 12px;
                    padding-top: 9px;
                    border-top: 1px solid #293b53;
                    color: #91a4bf;
                    font-size: 11px;
                }
                .source-item { margin: 3px 0; }
            </style></head><body>
            """
        ]

        for message in history:
            role = message["role"]
            content = html.escape(message["content"]).replace("\n", "<br>")

            if role == "user":
                parts.append(
                    f"<div class='message user'>"
                    f"<div class='role'>YOU</div>"
                    f"<div class='content'>{content}</div>"
                    f"</div>"
                )
            else:
                parts.append(
                    f"<div class='message assistant'>"
                    f"<div class='role'>MEDNEXUS AI</div>"
                    f"<div class='content'>{content}</div>"
                )

                sources = message.get("sources", [])
                if sources:
                    parts.append("<div class='sources'><b>REFERENCES</b>")
                    for source in sources:
                        name = html.escape(str(source.get("source", "Document")))
                        page = html.escape(str(source.get("page", "?")))
                        parts.append(
                            f"<div class='source-item'>📄 {name} · Page {page}</div>"
                        )
                    parts.append("</div>")

                parts.append("</div>")

        parts.append("</body></html>")

        self.chat_display.setHtml("".join(parts))
        self.chat_display.moveCursor(QTextCursor.End)

        self.fade_animation = QPropertyAnimation(
            self.chat_opacity, b"opacity", self
        )
        self.fade_animation.setDuration(300)
        self.fade_animation.setStartValue(0.65)
        self.fade_animation.setEndValue(1.0)
        self.fade_animation.setEasingCurve(QEasingCurve.OutCubic)
        self.fade_animation.start()

    # ================= UPLOAD PDF =================

    def upload_pdf(self):

        if self.pdf_worker and self.pdf_worker.isRunning():
            return

        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Medical PDF Files",
            "",
            "PDF Files (*.pdf)"
        )

        if not files:
            return

        self.status_label.setText("Processing documents...")

        self.document_status.setText(
            "Processing selected PDFs..."
        )

        self.send_button.setEnabled(False)

        self.pdf_worker = PDFWorker(files, self.chunks)

        self.pdf_worker.success.connect(
            self.pdf_processed
        )

        self.pdf_worker.error.connect(
            self.pdf_error
        )

        self.pdf_worker.finished.connect(
            lambda: self.send_button.setEnabled(True)
        )

        self.pdf_worker.start()

    def pdf_processed(self, count):

        self.index, self.chunks = load_index()
        self.refresh_document_list()

        self.document_status.setText(
            f"{self.document_list.count()} medical PDF(s) · {len(self.chunks)} text chunks"
        )

        self.status_label.setText(
            "Documents processed successfully"
        )

        QMessageBox.information(
            self,
            "Success",
            f"PDF processing completed!\n{count} chunks created."
        )
    def pdf_error(self, error):
        print("DEBUG pdf_error:", repr(error))
        self.status_label.setText("PDF processing failed")
        msg = str(error).strip() if error else "Empty error message received from PDF worker."
        QMessageBox.critical(
            self,
            "Processing Error",
            msg
        )
    # ================= SEND QUESTION =================

    def send_message(self):

        question = self.question_input.text().strip()

        if not question:
            return

        if self.index is None:
            QMessageBox.warning(
                self,
                "No Documents",
                "Please upload and process PDF documents first."
            )
            return

        if self.answer_worker and self.answer_worker.isRunning():
            return

        history = get_messages(self.active_chat_id)

        save_message(
            self.active_chat_id,
            "user",
            question
        )

        if not history:
            update_chat_title(
                self.active_chat_id,
                question
            )

        self.last_question = question
        self.answer_chat_id = self.active_chat_id
        self.question_input.clear()

        self.refresh_chat_list()
        self.display_chat()

        self.status_label.setText(
            "●  THINKING  ·  SEARCHING AND GENERATING..."
        )

        if hasattr(self.thinking_indicator, "start"):
         self.thinking_indicator.start()
        else:
         self.thinking_indicator.setVisible(True)
        if hasattr(self.ai_core, "set_active"):
         self.ai_core.set_active(True)
        self.send_button.setEnabled(False)

        self.answer_worker = AnswerWorker(
            question,
            history,
            self.index,
            self.chunks
        )

        self.answer_worker.success.connect(
            self.answer_received
        )

        self.answer_worker.error.connect(
            self.answer_error
        )

        self.answer_worker.finished.connect(
            lambda: self.send_button.setEnabled(True)
        )

        self.answer_worker.start()

    def answer_received(self, response):

        if hasattr(self.thinking_indicator, "stop"):
         self.thinking_indicator.stop()
        else:
         self.thinking_indicator.setVisible(False)
        if hasattr(self.ai_core, "set_active"):
         self.ai_core.set_active(False)

        target_chat_id = getattr(self, "answer_chat_id", self.active_chat_id)
        save_message(
            target_chat_id,
            "assistant",
            response["answer"],
            response["sources"]
        )
        last_question = getattr(self, "last_question", "")
        save_answer_to_archive(target_chat_id, last_question, response["answer"], response["sources"])

        self.status_label.setText("●  READY")
        if self.active_chat_id == target_chat_id:
            self.display_chat()

    def answer_error(self, error):

     if hasattr(self.thinking_indicator, "stop"):
      self.thinking_indicator.stop()
     else:
      self.thinking_indicator.setVisible(False)
     if hasattr(self.ai_core, "set_active"):
      self.ai_core.set_active(False)

     target_chat_id = getattr(self, "answer_chat_id", self.active_chat_id)
     save_message(
            target_chat_id,
            "assistant",
            f"Error: {error}"
        )

     self.status_label.setText("●  ERROR")
     if self.active_chat_id == target_chat_id:
      self.display_chat()


# ================= RUN =================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = MedicalAssistant()
    window.show()

    sys.exit(app.exec())