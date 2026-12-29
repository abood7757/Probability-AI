import sqlite3
import json
from pathlib import Path

DB_PATH = Path(__file__).with_name("probability.db")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with get_db() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS games (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id INTEGER NOT NULL,
            label TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            FOREIGN KEY (game_id) REFERENCES games(id)
                ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS rounds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id INTEGER NOT NULL,
            generated_item_id INTEGER NOT NULL,
            actual_item_id INTEGER,
            is_correct INTEGER,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (game_id) REFERENCES games(id)
                ON DELETE CASCADE,
            FOREIGN KEY (generated_item_id) REFERENCES items(id),
            FOREIGN KEY (actual_item_id) REFERENCES items(id)
        );

        CREATE INDEX IF NOT EXISTS idx_rounds_game
        ON rounds(game_id);

        CREATE INDEX IF NOT EXISTS idx_items_game
        ON items(game_id);
        """)
        columns = {
            row["name"]
            for row in db.execute("PRAGMA table_info(rounds)").fetchall()
        }

        if "probabilities_json" not in columns:
            db.execute(
                "ALTER TABLE rounds ADD COLUMN probabilities_json TEXT"
            )


def create_game(name, labels):
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO games (name) VALUES (?)",
            (name,)
        )
        game_id = cur.lastrowid

        for label in labels:
            db.execute(
                "INSERT INTO items (game_id, label) VALUES (?, ?)",
                (game_id, label)
            )

        return game_id


def get_games():
    with get_db() as db:
        return db.execute("""
            SELECT g.*,
                   COUNT(DISTINCT i.id) AS item_count,
                   COUNT(DISTINCT r.id) AS round_count
            FROM games g
            LEFT JOIN items i ON i.game_id = g.id
            LEFT JOIN rounds r ON r.game_id = g.id
            GROUP BY g.id
            ORDER BY g.updated_at DESC, g.id DESC
        """).fetchall()


def get_game(game_id):
    with get_db() as db:
        game = db.execute(
            "SELECT * FROM games WHERE id = ?",
            (game_id,)
        ).fetchone()

        if not game:
            return None

        items = db.execute(
            "SELECT * FROM items WHERE game_id = ? ORDER BY id",
            (game_id,)
        ).fetchall()

        rounds = db.execute("""
            SELECT r.*,
                   gi.label AS generated_label,
                   ai.label AS actual_label
            FROM rounds r
            JOIN items gi ON gi.id = r.generated_item_id
            LEFT JOIN items ai ON ai.id = r.actual_item_id
            WHERE r.game_id = ?
            ORDER BY r.id
        """, (game_id,)).fetchall()

        return {"game": game, "items": items, "rounds": rounds}


def save_round(game_id, generated_item_id, actual_item_id):
    is_correct = int(generated_item_id == actual_item_id)

    with get_db() as db:
        db.execute("""
            INSERT INTO rounds
            (game_id, generated_item_id, actual_item_id, is_correct)
            VALUES (?, ?, ?, ?)
        """, (game_id, generated_item_id, actual_item_id, is_correct))

        db.execute(
            "UPDATE games SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (game_id,)
        )

    return is_correct


def rename_item(item_id, new_label):
    with get_db() as db:
        db.execute(
            "UPDATE items SET label = ? WHERE id = ?",
            (new_label, item_id)
        )
def create_pending_round(game_id, generated_item_id, probabilities=None):
    with get_db() as db:
        pending = db.execute("""
            SELECT id FROM rounds
            WHERE game_id = ? AND actual_item_id IS NULL
            LIMIT 1
        """, (game_id,)).fetchone()

        if pending:
            raise ValueError("هناك جولة لم يتم تقييمها بعد.")

        item = db.execute("""
            SELECT id FROM items
            WHERE id = ? AND game_id = ? AND active = 1
        """, (generated_item_id, game_id)).fetchone()

        if not item:
            raise ValueError("العنصر المولّد غير صالح.")

        probabilities_json = (
            json.dumps(probabilities, ensure_ascii=False)
            if probabilities is not None else None
        )

        cur = db.execute("""
            INSERT INTO rounds (
                game_id,
                generated_item_id,
                probabilities_json
            )
            VALUES (?, ?, ?)
        """, (
            game_id,
            generated_item_id,
            probabilities_json
        ))

        db.execute(
            "UPDATE games SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (game_id,)
        )

        return cur.lastrowid






def get_pending_round(game_id):
    with get_db() as db:
        return db.execute("""
            SELECT r.*, i.label AS generated_label
            FROM rounds r
            JOIN items i ON i.id = r.generated_item_id
            WHERE r.game_id = ? AND r.actual_item_id IS NULL
            ORDER BY r.id DESC LIMIT 1
        """, (game_id,)).fetchone()


def evaluate_pending_round(game_id, actual_item_id):
    with get_db() as db:
        pending = db.execute("""
            SELECT * FROM rounds
            WHERE game_id = ? AND actual_item_id IS NULL
            ORDER BY id DESC LIMIT 1
        """, (game_id,)).fetchone()

        if not pending:
            raise ValueError("لا توجد جولة تنتظر التقييم.")

        item = db.execute("""
            SELECT id FROM items
            WHERE id = ? AND game_id = ? AND active = 1
        """, (actual_item_id, game_id)).fetchone()

        if not item:
            raise ValueError("اختر عنصراً صحيحاً من هذه اللعبة.")

        correct = int(pending["generated_item_id"] == actual_item_id)

        db.execute("""
            UPDATE rounds
            SET actual_item_id = ?, is_correct = ?
            WHERE id = ?
        """, (actual_item_id, correct, pending["id"]))

        db.execute(
            "UPDATE games SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (game_id,)
        )

        return correct


def get_learning_history(game_id):
    with get_db() as db:
        rows = db.execute("""
            SELECT i.label
            FROM rounds r
            JOIN items i ON i.id = r.actual_item_id
            WHERE r.game_id = ?
              AND r.actual_item_id IS NOT NULL
            ORDER BY r.id ASC
        """, (game_id,)).fetchall()

        return [row["label"] for row in rows]
