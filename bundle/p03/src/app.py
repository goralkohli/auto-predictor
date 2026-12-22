"""Modern CustomTkinter desktop application for CPL Pattern Predictor."""

import json
from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Dict, List, Optional, Tuple

import customtkinter as ctk

from src.ai_council import PROVIDERS, CouncilVote, build_evidence_prompt, query_ai_council
from src.engine import compute_elo_ratings, predict_match
from src.models import MatchRecord, PredictionResult, get_possible_outcomes
from src.parser import load_dataset
from src.recorder import record_match_result


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

DEFAULT_LEAGUES = {
    "CPL": {
        "patterns": r"E:\SRL\02 CPL\Patterns.txt",
        "wd": r"E:\SRL\02 CPL\WICKET DECISION\WICKET DECISION.txt",
    },
    "IPL": {
        "patterns": r"E:\SRL\01 IPL\1.01 PATTERNS.txt",
        "wd": r"E:\SRL\01 IPL\1.01 WICKET DECISION\WICKET DECISIONS.txt",
    },
}
CONFIG_PATH = Path(__file__).resolve().parent.parent / "app_config.json"


class CPLPatternApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("SRL Pattern Predictor (CPL & IPL) — Twin, Slot, Role & Elo Analyzer")
        self.geometry("1240x820")
        self.minsize(1050, 700)

        self.active_league = "CPL"
        self.league_paths = {
            k: {"patterns": Path(v["patterns"]), "wd": Path(v["wd"])}
            for k, v in DEFAULT_LEAGUES.items()
        }
        self.ai_settings: Dict[str, Dict[str, object]] = {
            k: {"enabled": False, "api_key": "", "model": cfg.default_model}
            for k, cfg in PROVIDERS.items()
        }
        self._load_config()

        self.patterns_path = self.league_paths[self.active_league]["patterns"]
        self.wd_path = self.league_paths[self.active_league]["wd"]

        self.completed: List[MatchRecord] = []
        self.upcoming: List[MatchRecord] = []
        self.teams: List[str] = ["ABF", "BR", "GAW", "JK", "SKN", "SLK", "TKR"]
        self.current_prediction: Optional[PredictionResult] = None

        self._build_ui()
        self.reload_data()

    def _load_config(self) -> None:
        if CONFIG_PATH.exists():
            try:
                data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                if data.get("active_league") in DEFAULT_LEAGUES:
                    self.active_league = data["active_league"]
                leagues_cfg = data.get("leagues", {})
                for lg in DEFAULT_LEAGUES:
                    if lg in leagues_cfg:
                        if leagues_cfg[lg].get("patterns"):
                            self.league_paths[lg]["patterns"] = Path(leagues_cfg[lg]["patterns"])
                        if leagues_cfg[lg].get("wd"):
                            self.league_paths[lg]["wd"] = Path(leagues_cfg[lg]["wd"])
                ai_cfg = data.get("ai_settings", {})
                deprecated_models = {
                    "gemini-2.5-flash": PROVIDERS["gemini"].default_model,
                    "deepseek/deepseek-chat-v3-0324:free": PROVIDERS["openrouter"].default_model,
                }
                for pk, pdata in ai_cfg.items():
                    if pk in self.ai_settings and isinstance(pdata, dict):
                        self.ai_settings[pk]["enabled"] = bool(pdata.get("enabled", False))
                        self.ai_settings[pk]["api_key"] = str(pdata.get("api_key", ""))
                        saved_model = str(pdata.get("model") or "")
                        if saved_model in deprecated_models:
                            self.ai_settings[pk]["model"] = deprecated_models[saved_model]
                        elif saved_model:
                            self.ai_settings[pk]["model"] = saved_model
            except Exception:
                pass

    def _save_config(self) -> None:
        try:
            CONFIG_PATH.write_text(
                json.dumps(
                    {
                        "active_league": self.active_league,
                        "leagues": {
                            lg: {
                                "patterns": str(paths["patterns"]),
                                "wd": str(paths["wd"]),
                            }
                            for lg, paths in self.league_paths.items()
                        },
                        "ai_settings": self.ai_settings,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=360)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- Top Bar ---
        top_bar = ctk.CTkFrame(self, corner_radius=8)
        top_bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=(10, 6))
        top_bar.grid_columnconfigure(1, weight=1)

        title_box = ctk.CTkFrame(top_bar, fg_color="transparent")
        title_box.grid(row=0, column=0, padx=14, pady=6, sticky="w")
        ctk.CTkLabel(
            title_box, text="SRL Pattern Predictor", font=ctk.CTkFont(size=18, weight="bold")
        ).pack(side="left", padx=(0, 12))
        self.league_switch = ctk.CTkSegmentedButton(
            title_box, values=["CPL", "IPL"], command=self._on_league_changed
        )
        self.league_switch.set(self.active_league)
        self.league_switch.pack(side="left")

        self.status_label = ctk.CTkLabel(
            top_bar, text="Loading dataset...", font=ctk.CTkFont(size=13), text_color="#9CA3AF"
        )
        self.status_label.grid(row=0, column=1, padx=10, pady=8, sticky="w")

        btn_frame = ctk.CTkFrame(top_bar, fg_color="transparent")
        btn_frame.grid(row=0, column=2, padx=10, pady=6, sticky="e")

        ctk.CTkButton(btn_frame, text="Set Patterns.txt", width=120, command=self._browse_patterns).pack(side="left", padx=4)
        ctk.CTkButton(btn_frame, text="Set WICKET DECISION", width=145, command=self._browse_wd).pack(side="left", padx=4)
        ctk.CTkButton(btn_frame, text="Reload Data", width=105, fg_color="#059669", hover_color="#047857", command=self.reload_data).pack(side="left", padx=4)

        # --- Left Panel: Match & Toss Input ---
        left_panel = ctk.CTkFrame(self, corner_radius=8)
        left_panel.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=(0, 12))
        left_panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            left_panel, text="1. Select Match", font=ctk.CTkFont(size=15, weight="bold")
        ).grid(row=0, column=0, padx=14, pady=(14, 6), sticky="w")

        self.upcoming_var = ctk.StringVar(value="Custom Match")
        self.upcoming_menu = ctk.CTkOptionMenu(
            left_panel, variable=self.upcoming_var, values=["Custom Match"], command=self._on_upcoming_selected
        )
        self.upcoming_menu.grid(row=1, column=0, padx=14, pady=(0, 10), sticky="ew")

        # Grid for match fields
        fields = ctk.CTkFrame(left_panel, fg_color="transparent")
        fields.grid(row=2, column=0, padx=14, pady=4, sticky="ew")
        fields.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(fields, text="Seq #").grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(fields, text="Match ID").grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.seq_entry = ctk.CTkEntry(fields, placeholder_text="e.g. 263")
        self.seq_entry.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.mid_entry = ctk.CTkEntry(fields, placeholder_text="e.g. 16122602")
        self.mid_entry.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(0, 8))

        ctk.CTkLabel(fields, text="Home Team").grid(row=2, column=0, sticky="w")
        ctk.CTkLabel(fields, text="Away Team").grid(row=2, column=1, sticky="w", padx=(8, 0))
        self.home_var = ctk.StringVar(value="BR")
        self.away_var = ctk.StringVar(value="SLK")
        self.home_menu = ctk.CTkOptionMenu(fields, variable=self.home_var, values=self.teams, command=lambda _: self._update_toss_labels())
        self.home_menu.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        self.away_menu = ctk.CTkOptionMenu(fields, variable=self.away_var, values=self.teams, command=lambda _: self._update_toss_labels())
        self.away_menu.grid(row=3, column=1, sticky="ew", padx=(8, 0), pady=(0, 8))

        ctk.CTkLabel(fields, text="Slot (01/02/03/04)").grid(row=4, column=0, sticky="w")
        ctk.CTkLabel(fields, text="Time (e.g. 1230)").grid(row=4, column=1, sticky="w", padx=(8, 0))
        self.slot_entry = ctk.CTkEntry(fields, placeholder_text="02")
        self.slot_entry.grid(row=5, column=0, sticky="ew", pady=(0, 8))
        self.time_entry = ctk.CTkEntry(fields, placeholder_text="1230")
        self.time_entry.grid(row=5, column=1, sticky="ew", padx=(8, 0), pady=(0, 8))

        # Toss Section
        ctk.CTkLabel(
            left_panel, text="2. Toss & Decision Hint", font=ctk.CTkFont(size=15, weight="bold")
        ).grid(row=3, column=0, padx=14, pady=(12, 6), sticky="w")

        ctk.CTkLabel(left_panel, text="Who won the toss?").grid(row=4, column=0, padx=14, sticky="w")
        self.toss_side_var = ctk.StringVar(value="HOME")
        toss_side_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        toss_side_frame.grid(row=5, column=0, padx=14, pady=(4, 8), sticky="ew")
        self.rb_home_toss = ctk.CTkRadioButton(toss_side_frame, text="Home (BR)", variable=self.toss_side_var, value="HOME")
        self.rb_home_toss.pack(side="left", padx=(0, 16))
        self.rb_away_toss = ctk.CTkRadioButton(toss_side_frame, text="Away (SLK)", variable=self.toss_side_var, value="AWAY")
        self.rb_away_toss.pack(side="left")

        ctk.CTkLabel(left_panel, text="Elected to:").grid(row=6, column=0, padx=14, sticky="w")
        self.toss_dec_var = ctk.StringVar(value="BAT")
        toss_dec_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        toss_dec_frame.grid(row=7, column=0, padx=14, pady=(4, 12), sticky="ew")
        ctk.CTkRadioButton(toss_dec_frame, text="Bat First", variable=self.toss_dec_var, value="BAT").pack(side="left", padx=(0, 20))
        ctk.CTkRadioButton(toss_dec_frame, text="Bowl First", variable=self.toss_dec_var, value="BOWL").pack(side="left")

        ctk.CTkButton(
            left_panel,
            text="ANALYZE & PREDICT",
            height=44,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self.run_prediction,
        ).grid(row=8, column=0, padx=14, pady=(8, 12), sticky="ew")

        # Quick summary box in left panel
        self.left_info_box = ctk.CTkTextbox(left_panel, height=180, font=ctk.CTkFont(size=12))
        self.left_info_box.grid(row=9, column=0, padx=14, pady=(4, 14), sticky="nsew")
        left_panel.grid_rowconfigure(9, weight=1)

        # --- Right Panel: Predictions & Deep Analysis ---
        right_panel = ctk.CTkFrame(self, fg_color="transparent")
        right_panel.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=(0, 12))
        right_panel.grid_columnconfigure(0, weight=1)
        right_panel.grid_rowconfigure(2, weight=1)

        # Primary Card
        self.primary_card = ctk.CTkFrame(right_panel, corner_radius=8, border_width=2, border_color="#10B981")
        self.primary_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.primary_card.grid_columnconfigure(0, weight=1)

        self.primary_header = ctk.CTkLabel(
            self.primary_card,
            text="PRIMARY PREDICTION — Click 'ANALYZE & PREDICT'",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#34D399",
        )
        self.primary_header.grid(row=0, column=0, columnspan=2, padx=14, pady=(10, 4), sticky="w")

        self.p_pat_label = ctk.CTkEntry(self.primary_card, font=ctk.CTkFont(family="Consolas", size=13))
        self.p_pat_label.grid(row=1, column=0, padx=(14, 6), pady=3, sticky="ew")
        ctk.CTkButton(self.primary_card, text="Copy Patterns", width=120, command=lambda: self._copy_entry(self.p_pat_label)).grid(row=1, column=1, padx=(0, 14), pady=3)

        self.p_wd_label = ctk.CTkEntry(self.primary_card, font=ctk.CTkFont(family="Consolas", size=13))
        self.p_wd_label.grid(row=2, column=0, padx=(14, 6), pady=(3, 10), sticky="ew")
        ctk.CTkButton(self.primary_card, text="Copy WD Code", width=120, command=lambda: self._copy_entry(self.p_wd_label)).grid(row=2, column=1, padx=(0, 14), pady=(3, 10))

        # Alternate Card
        self.alt_card = ctk.CTkFrame(right_panel, corner_radius=8, border_width=1, border_color="#4B5563")
        self.alt_card.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.alt_card.grid_columnconfigure(0, weight=1)

        self.alt_header = ctk.CTkLabel(
            self.alt_card,
            text="ALTERNATE SCENARIO",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#FBBF24",
        )
        self.alt_header.grid(row=0, column=0, columnspan=2, padx=14, pady=(8, 2), sticky="w")

        self.a_pat_label = ctk.CTkEntry(self.alt_card, font=ctk.CTkFont(family="Consolas", size=12))
        self.a_pat_label.grid(row=1, column=0, padx=(14, 6), pady=2, sticky="ew")
        ctk.CTkButton(self.alt_card, text="Copy Alt Pat", width=120, fg_color="#4B5563", hover_color="#374151", command=lambda: self._copy_entry(self.a_pat_label)).grid(row=1, column=1, padx=(0, 14), pady=2)

        self.a_wd_label = ctk.CTkEntry(self.alt_card, font=ctk.CTkFont(family="Consolas", size=12))
        self.a_wd_label.grid(row=2, column=0, padx=(14, 6), pady=(2, 8), sticky="ew")
        ctk.CTkButton(self.alt_card, text="Copy Alt WD", width=120, fg_color="#4B5563", hover_color="#374151", command=lambda: self._copy_entry(self.a_wd_label)).grid(row=2, column=1, padx=(0, 14), pady=(2, 8))

        # Tabs
        self.tabs = ctk.CTkTabview(right_panel)
        self.tabs.grid(row=2, column=0, sticky="nsew")

        for tab_name in ["Rationale & Signals", "AI Council (Free & API)", "Exact Twins & H2H", "Slot & Role Splits", "Elo & Form", "Record Result"]:
            self.tabs.add(tab_name)

        self.rationale_box = self._make_textbox(self.tabs.tab("Rationale & Signals"))
        self._build_ai_council_tab(self.tabs.tab("AI Council (Free & API)"))
        self.twins_box = self._make_textbox(self.tabs.tab("Exact Twins & H2H"))
        self.splits_box = self._make_textbox(self.tabs.tab("Slot & Role Splits"))
        self.elo_box = self._make_textbox(self.tabs.tab("Elo & Form"))
        self._build_record_tab(self.tabs.tab("Record Result"))

    def _make_textbox(self, parent: ctk.CTkFrame) -> ctk.CTkTextbox:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)
        tb = ctk.CTkTextbox(parent, font=ctk.CTkFont(family="Consolas", size=13))
        tb.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        return tb

    def _build_ai_council_tab(self, parent: ctk.CTkFrame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(3, weight=1)

        # Action bar
        top = ctk.CTkFrame(parent, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 4))
        ctk.CTkButton(
            top,
            text="Copy Prompt for Free Web Chat (ChatGPT / DeepSeek / Grok / Gemini)",
            fg_color="#059669",
            hover_color="#047857",
            command=self._copy_ai_prompt,
        ).pack(side="left", padx=(0, 8))
        self.ask_council_btn = ctk.CTkButton(
            top,
            text="Ask Enabled AI APIs",
            fg_color="#7C3AED",
            hover_color="#6D28D9",
            command=self._run_ai_council,
        )
        self.ask_council_btn.pack(side="left", padx=(0, 8))
        self.ai_status_label = ctk.CTkLabel(top, text="Run 'ANALYZE & PREDICT' first.", text_color="#9CA3AF")
        self.ai_status_label.pack(side="left", padx=6)

        # Provider config grid (collapsible-feeling compact frame)
        cfg_frame = ctk.CTkFrame(parent)
        cfg_frame.grid(row=1, column=0, sticky="ew", padx=6, pady=4)
        cfg_frame.grid_columnconfigure(2, weight=1)
        cfg_frame.grid_columnconfigure(3, weight=1)

        self.ai_widgets: Dict[str, Tuple[ctk.BooleanVar, ctk.CTkEntry, ctk.CTkEntry]] = {}
        for row_idx, (pk, cfg) in enumerate(PROVIDERS.items()):
            saved = self.ai_settings.get(pk, {})
            var = ctk.BooleanVar(value=bool(saved.get("enabled", False)))
            cb = ctk.CTkCheckBox(cfg_frame, text=cfg.label, variable=var, width=210)
            cb.grid(row=row_idx, column=0, padx=8, pady=3, sticky="w")

            ctk.CTkLabel(cfg_frame, text=cfg.free_note, font=ctk.CTkFont(size=11), text_color="#9CA3AF").grid(
                row=row_idx, column=1, padx=4, pady=3, sticky="w"
            )

            key_entry = ctk.CTkEntry(cfg_frame, placeholder_text="Paste API key (optional)", show="*")
            if saved.get("api_key"):
                key_entry.insert(0, str(saved["api_key"]))
            key_entry.grid(row=row_idx, column=2, padx=4, pady=3, sticky="ew")

            mod_entry = ctk.CTkEntry(cfg_frame, placeholder_text=cfg.default_model)
            mod_entry.insert(0, str(saved.get("model") or cfg.default_model))
            mod_entry.grid(row=row_idx, column=3, padx=(4, 8), pady=3, sticky="ew")

            self.ai_widgets[pk] = (var, key_entry, mod_entry)

        ctk.CTkLabel(
            parent,
            text="Council Votes & Evidence Prompt (Ready to paste into any free LLM chat or API):",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=2, column=0, padx=8, pady=(4, 2), sticky="w")

        self.ai_output_box = ctk.CTkTextbox(parent, font=ctk.CTkFont(family="Consolas", size=12))
        self.ai_output_box.grid(row=3, column=0, sticky="nsew", padx=6, pady=(0, 6))

    def _sync_ai_settings_from_ui(self) -> List[Tuple[str, str, str]]:
        enabled: List[Tuple[str, str, str]] = []
        for pk, (var, key_entry, mod_entry) in self.ai_widgets.items():
            is_on = bool(var.get())
            api_key = key_entry.get().strip()
            model = mod_entry.get().strip() or PROVIDERS[pk].default_model
            self.ai_settings[pk] = {"enabled": is_on, "api_key": api_key, "model": model}
            if is_on and api_key:
                enabled.append((pk, api_key, model))
        self._save_config()
        return enabled

    def _copy_ai_prompt(self) -> None:
        if not self.current_prediction:
            messagebox.showinfo("No Prediction", "Click 'ANALYZE & PREDICT' first.")
            return
        prompt = build_evidence_prompt(self.current_prediction, self.completed)
        self.clipboard_clear()
        self.clipboard_append(prompt)
        self.ai_status_label.configure(text="Evidence prompt copied! Paste into ChatGPT / DeepSeek / Grok.", text_color="#34D399")

    def _run_ai_council(self) -> None:
        if not self.current_prediction:
            messagebox.showinfo("No Prediction", "Click 'ANALYZE & PREDICT' first.")
            return
        enabled = self._sync_ai_settings_from_ui()
        if not enabled:
            messagebox.showwarning(
                "No API Key Enabled",
                "Check at least one provider and paste its free/paid API key, or use 'Copy Prompt for Free Web Chat'.",
            )
            return

        self.ask_council_btn.configure(state="disabled")
        self.ai_status_label.configure(text=f"Querying {len(enabled)} LLM(s) in parallel...", text_color="#FBBF24")
        pred_snapshot = self.current_prediction
        comp_snapshot = list(self.completed)

        def worker() -> None:
            prompt, votes = query_ai_council(pred_snapshot, comp_snapshot, enabled)
            self.after(0, lambda: self._render_ai_council_results(pred_snapshot, prompt, votes))

        threading.Thread(target=worker, daemon=True).start()

    def _render_ai_council_results(self, res: PredictionResult, prompt: str, votes: List[CouncilVote]) -> None:
        self.ask_council_btn.configure(state="normal")
        p_code = res.primary_spec.wd_code
        a_code = res.alternate_spec.wd_code

        tally = {p_code: 1, a_code: 0}  # Engine counts as 1 baseline vote
        lines = [
            "=== AI COUNCIL VOTE TALLY ===",
            f"  [Statistical Engine] -> {p_code} ({res.primary_win_prob*100:.1f}%, {res.confidence})",
        ]
        for v in votes:
            if v.error:
                lines.append(f"  [{v.provider_label} ({v.model})] -> ERROR: {v.error}")
            else:
                if v.pick_code in tally:
                    tally[v.pick_code] += 1
                lines.append(f"  [{v.provider_label} ({v.model})] -> {v.pick_code} ({v.confidence})")
                lines.append(f"      Reason: {v.reason}")

        total_valid = tally[p_code] + tally[a_code]
        winner_code = p_code if tally[p_code] >= tally[a_code] else a_code
        lines.extend([
            "-" * 78,
            f"CONSENSUS: {winner_code} ({tally[winner_code]}/{total_valid} votes incl. Statistical Engine)",
            "",
            "=== GENERATED EVIDENCE PROMPT (For Free Web Chat) ===",
            prompt,
        ])
        self._set_box(self.ai_output_box, "\n".join(lines))
        self.ai_status_label.configure(text=f"Council complete: {winner_code} ({tally[winner_code]}/{total_valid})", text_color="#34D399")

    def _build_record_tab(self, parent: ctk.CTkFrame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            parent,
            text="Record Actual Result back to Patterns.txt & WICKET DECISION.txt (Automatic Timestamped Backup)",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, padx=14, pady=(14, 8), sticky="w")

        form = ctk.CTkFrame(parent)
        form.grid(row=1, column=0, padx=14, pady=6, sticky="ew")
        form.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(form, text="Actual Outcome Code:").grid(row=0, column=0, padx=10, pady=8, sticky="w")
        self.rec_code_var = ctk.StringVar(value="H-D-TW")
        self.rec_code_menu = ctk.CTkOptionMenu(
            form,
            variable=self.rec_code_var,
            values=["H-D-TW", "H-C-TL", "A-C-TW", "A-D-TL", "A-D-TW", "A-C-TL", "H-C-TW", "H-D-TL"],
        )
        self.rec_code_menu.grid(row=0, column=1, padx=10, pady=8, sticky="ew")

        ctk.CTkLabel(form, text="Match Score (Home-Away):").grid(row=1, column=0, padx=10, pady=8, sticky="w")
        self.rec_score_entry = ctk.CTkEntry(form, placeholder_text="e.g. 155/4(18.4)-151/6")
        self.rec_score_entry.grid(row=1, column=1, padx=10, pady=8, sticky="ew")

        ctk.CTkButton(
            parent,
            text="SAVE RESULT TO FILES (WITH BACKUP)",
            height=40,
            fg_color="#059669",
            hover_color="#047857",
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self._save_result,
        ).grid(row=2, column=0, padx=14, pady=12, sticky="w")

        self.rec_status = ctk.CTkLabel(parent, text="", text_color="#9CA3AF")
        self.rec_status.grid(row=3, column=0, padx=14, pady=4, sticky="w")

    def _on_league_changed(self, league: str) -> None:
        self.active_league = league
        self.patterns_path = self.league_paths[league]["patterns"]
        self.wd_path = self.league_paths[league]["wd"]
        self._save_config()
        self.reload_data()

    def _browse_patterns(self) -> None:
        p = filedialog.askopenfilename(title="Select Patterns.txt", filetypes=[("Text Files", "*.txt"), ("All", "*.*")])
        if p:
            self.patterns_path = Path(p)
            self.league_paths[self.active_league]["patterns"] = self.patterns_path
            self._save_config()
            self.reload_data()

    def _browse_wd(self) -> None:
        p = filedialog.askopenfilename(title="Select WICKET DECISION.txt", filetypes=[("Text Files", "*.txt"), ("All", "*.*")])
        if p:
            self.wd_path = Path(p)
            self.league_paths[self.active_league]["wd"] = self.wd_path
            self._save_config()
            self.reload_data()

    def reload_data(self) -> None:
        try:
            self.completed, self.upcoming, loaded_teams = load_dataset(self.patterns_path, self.wd_path)
            if loaded_teams:
                self.teams = loaded_teams
                self.home_menu.configure(values=self.teams)
                self.away_menu.configure(values=self.teams)

            last_seq = self.completed[-1].seq_num if self.completed else 0
            self.status_label.configure(
                text=f"Loaded {len(self.completed)} completed (up to #{last_seq}) | {len(self.upcoming)} upcoming | {self.patterns_path}",
                text_color="#34D399",
            )

            upcoming_labels = [f"{m.seq_num} | {m.match_id} | {m.fixture}" for m in self.upcoming]
            upcoming_labels.append("Custom Match")
            self.upcoming_menu.configure(values=upcoming_labels)

            if self.upcoming:
                self.upcoming_var.set(upcoming_labels[0])
                self._on_upcoming_selected(upcoming_labels[0])
            else:
                self.upcoming_var.set("Custom Match")
                next_seq = last_seq + 1
                self.seq_entry.delete(0, tk.END)
                self.seq_entry.insert(0, str(next_seq))

            self._refresh_left_elo_preview()
        except Exception as exc:
            self.status_label.configure(text=f"Error loading data: {exc}", text_color="#F87171")

    def _refresh_left_elo_preview(self) -> None:
        ratings = compute_elo_ratings(self.completed, self.teams)
        lines = ["LIVE ELO STANDINGS", "-" * 28]
        for idx, (t, r) in enumerate(sorted(ratings.items(), key=lambda x: x[1], reverse=True), 1):
            lines.append(f"  {idx}. {t:<4} : {r:6.1f}")
        self.left_info_box.delete("1.0", tk.END)
        self.left_info_box.insert("1.0", "\n".join(lines))

    def _on_upcoming_selected(self, choice: str) -> None:
        if choice == "Custom Match":
            self._update_toss_labels()
            return
        try:
            seq = int(choice.split("|")[0].strip())
        except ValueError:
            return
        match = next((m for m in self.upcoming if m.seq_num == seq), None)
        if not match:
            return
        self.seq_entry.delete(0, tk.END)
        self.seq_entry.insert(0, str(match.seq_num))
        self.mid_entry.delete(0, tk.END)
        self.mid_entry.insert(0, match.match_id)
        self.slot_entry.delete(0, tk.END)
        self.slot_entry.insert(0, match.slot)
        self.time_entry.delete(0, tk.END)
        self.time_entry.insert(0, match.time_str)
        if match.home_team in self.teams:
            self.home_var.set(match.home_team)
        if match.away_team in self.teams:
            self.away_var.set(match.away_team)
        self._update_toss_labels()

    def _update_toss_labels(self) -> None:
        h = self.home_var.get()
        a = self.away_var.get()
        self.rb_home_toss.configure(text=f"Home ({h})")
        self.rb_away_toss.configure(text=f"Away ({a})")

    def _copy_entry(self, entry: ctk.CTkEntry) -> None:
        val = entry.get()
        if val:
            self.clipboard_clear()
            self.clipboard_append(val)

    def run_prediction(self) -> None:
        if not self.completed:
            messagebox.showwarning("No Data", "No completed matches loaded.")
            return
        try:
            seq_num = int(self.seq_entry.get().strip())
        except ValueError:
            messagebox.showerror("Invalid Input", "Seq # must be an integer.")
            return

        match_id = self.mid_entry.get().strip() or "00000000"
        slot = self.slot_entry.get().strip() or "01"
        time_str = self.time_entry.get().strip() or "0630"
        home = self.home_var.get().strip()
        away = self.away_var.get().strip()
        if home == away:
            messagebox.showerror("Invalid Input", "Home and Away teams must be different.")
            return

        toss_side = self.toss_side_var.get()
        toss_dec = self.toss_dec_var.get()

        res = predict_match(
            completed_matches=self.completed,
            seq_num=seq_num,
            match_id=match_id,
            slot=slot,
            home_team=home,
            away_team=away,
            time_str=time_str,
            toss_winner_side=toss_side,
            toss_decision=toss_dec,
        )
        self.current_prediction = res
        self._display_prediction(res)

    def _display_prediction(self, res: PredictionResult) -> None:
        p_win_team = res.home_team if res.primary_spec.match_winner == "HOME" else res.away_team
        a_win_team = res.home_team if res.alternate_spec.match_winner == "HOME" else res.away_team
        p_style = "Defends & Wins" if res.primary_spec.win_style == "DEFEND" else "Chases & Wins"
        a_style = "Defends & Wins" if res.alternate_spec.win_style == "DEFEND" else "Chases & Wins"

        self.primary_header.configure(
            text=f"PRIMARY: {p_win_team} {p_style}  [{res.primary_spec.wd_code}]  —  "
                 f"{res.primary_win_prob*100:.1f}% ({res.confidence} CONFIDENCE)"
        )
        self.p_pat_label.delete(0, tk.END)
        self.p_pat_label.insert(0, res.primary_patterns_line)
        self.p_wd_label.delete(0, tk.END)
        self.p_wd_label.insert(0, res.primary_wd_line)

        self.alt_header.configure(
            text=f"ALTERNATE: {a_win_team} {a_style}  [{res.alternate_spec.wd_code}]  —  "
                 f"{(1.0 - res.primary_win_prob)*100:.1f}%"
        )
        self.a_pat_label.delete(0, tk.END)
        self.a_pat_label.insert(0, res.alternate_patterns_line)
        self.a_wd_label.delete(0, tk.END)
        self.a_wd_label.insert(0, res.alternate_wd_line)

        # Update Record Result dropdown to the two valid outcomes for this toss
        h_spec, a_spec = get_possible_outcomes(res.toss_winner_side, res.toss_decision)
        self.rec_code_menu.configure(values=[res.primary_spec.wd_code, res.alternate_spec.wd_code])
        self.rec_code_var.set(res.primary_spec.wd_code)

        # Tab 1: Rationale & Signals
        rat_lines = [
            f"MATCH #{res.seq_num} ({res.match_id}): {res.fixture}",
            f"TOSS HINT: {res.toss_winner_team} ({res.toss_winner_side}) won toss and elected to {res.toss_decision}.",
            "=" * 78,
            "",
            "SEQUENTIAL & HISTORICAL RATIONALE:",
        ]
        for i, b in enumerate(res.rationale_bullets, 1):
            rat_lines.append(f"  {i}. {b}")
        rat_lines.extend(["", "WEIGHTED SIGNAL BREAKDOWN (P(Home Wins)):", "-" * 78])
        for key, (prob, desc) in res.signal_breakdown.items():
            rat_lines.append(f"  [{key:<12}] {desc}")
        self._set_box(self.rationale_box, "\n".join(rat_lines))

        # Tab 2: Exact Twins & H2H
        tw_lines = [
            f"=== EXACT IDENTICAL TWINS ({res.fixture} | Same Toss & Decision) [{len(res.exact_twins)}] ===",
        ]
        if res.exact_twins:
            for m in res.exact_twins:
                tw_lines.append(f"  #{m.seq_num:<3} | {m.fixture:<14} | {m.col2} {m.col3} {m.col6} | {m.wd_code} | {m.score}")
        else:
            tw_lines.append("  (None found for this exact time/slot + toss setup)")

        tw_lines.extend([
            "",
            f"=== VENUE + TOSS TWINS (All Slots for {res.home_team}-{res.away_team}) [{len(res.venue_toss_twins)}] ===",
        ])
        if res.venue_toss_twins:
            for m in res.venue_toss_twins:
                tw_lines.append(f"  #{m.seq_num:<3} | {m.fixture:<14} | {m.col2} {m.col3} {m.col6} | {m.wd_code} | {m.score}")
        else:
            tw_lines.append("  (None found)")

        tw_lines.extend([
            "",
            f"=== ALL HEAD-TO-HEAD MEETINGS ({res.home_team} vs {res.away_team}) [{len(res.h2h_matches)}] ===",
        ])
        for m in res.h2h_matches:
            tw_lines.append(f"  #{m.seq_num:<3} | {m.fixture:<14} | {m.col2} {m.col3} {m.col6} | {m.wd_code} | {m.score}")
        self._set_box(self.twins_box, "\n".join(tw_lines))

        # Tab 3: Slot & Role Splits
        sp_lines = [
            f"=== SLOT {res.slot} ({res.time_str}) WHEN {res.toss_winner_side} WINS TOSS & {res.toss_decision}S [{len(res.slot_toss_matches)}] ===",
        ]
        p_cnt = sum(1 for m in res.slot_toss_matches if m.wd_code == res.primary_spec.wd_code)
        a_cnt = sum(1 for m in res.slot_toss_matches if m.wd_code == res.alternate_spec.wd_code)
        sp_lines.append(f"  Summary: {res.primary_spec.wd_code} = {p_cnt} | {res.alternate_spec.wd_code} = {a_cnt}")
        sp_lines.append("-" * 78)
        for m in res.slot_toss_matches[-20:]:
            sp_lines.append(f"  #{m.seq_num:<3} | {m.fixture:<14} | {m.col2} {m.col3} {m.wd_code} | {m.score}")

        sp_lines.extend([
            "",
            f"=== {res.home_team} AS HOME IN THIS BAT/BOWL ROLE [{len(res.home_role_matches)}] ===",
        ])
        for m in res.home_role_matches[-15:]:
            sp_lines.append(f"  #{m.seq_num:<3} | {m.fixture:<14} | {m.wd_code} | {m.score}")

        sp_lines.extend([
            "",
            f"=== {res.away_team} AS AWAY IN THIS BAT/BOWL ROLE [{len(res.away_role_matches)}] ===",
        ])
        for m in res.away_role_matches[-15:]:
            sp_lines.append(f"  #{m.seq_num:<3} | {m.fixture:<14} | {m.wd_code} | {m.score}")
        self._set_box(self.splits_box, "\n".join(sp_lines))

        # Tab 4: Elo & Form
        el_lines = ["=== LIVE ELO RATINGS ==="]
        for idx, (t, r) in enumerate(sorted(res.elo_ratings.items(), key=lambda x: x[1], reverse=True), 1):
            marker = " <--" if t in (res.home_team, res.away_team) else ""
            el_lines.append(f"  {idx}. {t:<4} : {r:7.1f}{marker}")

        el_lines.extend(["", f"=== {res.home_team} LAST 5 MATCHES ==="])
        for m in [x for x in self.completed if res.home_team in (x.home_team, x.away_team)][-5:]:
            el_lines.append(f"  #{m.seq_num:<3} | {m.fixture:<14} | Winner: {m.winner_team:<4} | {m.wd_code} | {m.score}")

        el_lines.extend(["", f"=== {res.away_team} LAST 5 MATCHES ==="])
        for m in [x for x in self.completed if res.away_team in (x.home_team, x.away_team)][-5:]:
            el_lines.append(f"  #{m.seq_num:<3} | {m.fixture:<14} | Winner: {m.winner_team:<4} | {m.wd_code} | {m.score}")
        self._set_box(self.elo_box, "\n".join(el_lines))

        # Populate AI Council prompt preview immediately (zero API key needed)
        prompt = build_evidence_prompt(res, self.completed)
        self._set_box(
            self.ai_output_box,
            "=== EVIDENCE PROMPT READY (Click 'Copy Prompt for Free Web Chat' or 'Ask Enabled AI APIs') ===\n\n" + prompt,
        )
        self.ai_status_label.configure(text="Prompt ready for free web chat or enabled APIs.", text_color="#34D399")

    def _set_box(self, box: ctk.CTkTextbox, text: str) -> None:
        box.delete("1.0", tk.END)
        box.insert("1.0", text)

    def _save_result(self) -> None:
        try:
            seq_num = int(self.seq_entry.get().strip())
        except ValueError:
            messagebox.showerror("Invalid Seq #", "Please select or enter a valid Match Seq #.")
            return
        match_id = self.mid_entry.get().strip()
        slot = self.slot_entry.get().strip()
        home = self.home_var.get().strip()
        away = self.away_var.get().strip()
        time_str = self.time_entry.get().strip()
        fixture = f"{home}-{away}({time_str})"
        score = self.rec_score_entry.get().strip()
        wd_code = self.rec_code_var.get().strip()

        if not score:
            messagebox.showwarning("Missing Score", "Please enter the match score before saving.")
            return

        if not messagebox.askyesno(
            "Confirm Save",
            f"Record Match #{seq_num} ({fixture}) as:\nCode: {wd_code}\nScore: {score}\n\n"
            "Backups of both files will be created automatically.",
        ):
            return

        try:
            p_bak, w_bak = record_match_result(
                patterns_path=self.patterns_path,
                wd_path=self.wd_path,
                seq_num=seq_num,
                match_id=match_id,
                slot=slot,
                fixture=fixture,
                score=score,
                wd_code=wd_code,
            )
            self.rec_status.configure(
                text=f"Saved #{seq_num}! Backups: {p_bak.name}, {w_bak.name}",
                text_color="#34D399",
            )
            self.rec_score_entry.delete(0, tk.END)
            self.reload_data()
        except Exception as exc:
            messagebox.showerror("Save Failed", str(exc))


def main() -> None:
    app = CPLPatternApp()
    app.mainloop()


if __name__ == "__main__":
    main()
