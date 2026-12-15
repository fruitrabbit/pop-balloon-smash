import type { BalloonColorId, LeaderboardEntry } from './types';

const STORAGE_KEY = 'cyber_origin_pop_leaderboard_v1';
const PLAYER_COUNTER_KEY = 'cyber_origin_pop_player_counter_v1';
const MAX_ENTRIES = 10;

export function getNextDefaultNickname(peekOnly = false): string {
  try {
    const current = Number(localStorage.getItem(PLAYER_COUNTER_KEY) || '0');
    const next = Number.isFinite(current) && current >= 0 ? current + 1 : 1;
    if (!peekOnly) {
      localStorage.setItem(PLAYER_COUNTER_KEY, String(next));
    }
    return `CES Player ${String(next).padStart(3, '0')}`;
  } catch {
    return 'CES Player 001';
  }
}

export function loadLeaderboard(): LeaderboardEntry[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return sortEntries(parsed).slice(0, MAX_ENTRIES);
  } catch {
    return [];
  }
}

function sortEntries(entries: LeaderboardEntry[]): LeaderboardEntry[] {
  return [...entries].sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    if (b.correctHits !== a.correctHits) return b.correctHits - a.correctHits;
    if (a.brownHits !== b.brownHits) return a.brownHits - b.brownHits;
    return b.timestamp - a.timestamp;
  });
}

function saveLeaderboard(entries: LeaderboardEntry[]): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(entries.slice(0, MAX_ENTRIES)));
  } catch {
    // Ignore storage quota errors in private browsing modes
  }
}

export function recordRoundScore(params: {
  nickname: string;
  score: number;
  correctHits: number;
  brownHits: number;
  otherHits: number;
  targetColor: BalloonColorId;
}): {
  entry: LeaderboardEntry;
  rank: number | null; // 1-based rank if in Top 10, else null
  board: LeaderboardEntry[];
} {
  const cleanName = params.nickname.trim().slice(0, 22) || getNextDefaultNickname(false);
  const entry: LeaderboardEntry = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    nickname: cleanName,
    score: params.score,
    correctHits: params.correctHits,
    brownHits: params.brownHits,
    otherHits: params.otherHits,
    targetColor: params.targetColor,
    timestamp: Date.now(),
  };

  const existing = loadLeaderboard();
  const sorted = sortEntries([...existing, entry]).slice(0, MAX_ENTRIES);
  saveLeaderboard(sorted);

  const idx = sorted.findIndex((item) => item.id === entry.id);
  return {
    entry,
    rank: idx >= 0 ? idx + 1 : null,
    board: sorted,
  };
}

export function updateEntryNickname(entryId: string, newNickname: string): LeaderboardEntry[] {
  const trimmed = newNickname.trim().slice(0, 22);
  if (!trimmed) return loadLeaderboard();
  const board = loadLeaderboard();
  const updated = board.map((item) => (item.id === entryId ? { ...item, nickname: trimmed } : item));
  saveLeaderboard(updated);
  return updated;
}

export function clearLeaderboard(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

export function formatEntryTime(timestamp: number): string {
  const d = new Date(timestamp);
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  const hh = String(d.getHours()).padStart(2, '0');
  const mi = String(d.getMinutes()).padStart(2, '0');
  return `${mm}/${dd} ${hh}:${mi}`;
}
