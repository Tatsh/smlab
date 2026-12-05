"""
Generation with the shared encoder model.

Inference mirrors training: the song is separated into stems, resampled onto the fine beat grid, and
encoded once. The placement head then ranks every note slot and the selection head walks the chosen
ones in order, so both heads see the same reading of the music.

How many slots to keep is decided separately from which ones, because the placement head ranks well
but is not calibrated. Keeping the number a rating implies preserves the ranking and leaves quiet
passages empty, which is what a rest is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import logging

import librosa
import numpy as np
import torch

from smlab.audio import DEFAULT_SAMPLE_RATE
from smlab.constraints import (
    HOLD_CODES,
    HOLD_SLOTS,
    TAIL_CODE,
    Budget,
    crowded,
    panel_bias,
    panel_membership,
    permitted,
)
from smlab.dataset import SUBDIVISIONS_PER_BEAT, difficulty_index
from smlab.encoder import MAX_METER, MAX_RATE, MEASURE_SLOTS, STYLES
from smlab.features import fine_features, mixture_loudness
from smlab.heads import MAX_DELTA, ChartModel, SelectionBatch
from smlab.slots import choose_slots
from smlab.stems import separate

from .data import WINDOW_STEPS

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

    from smlab.generate import GenerationConfig
    from smlab.stems import Separator
    from smlab.timing import TimingData
    from smlab.vocab import Vocabulary

__all__ = ('encode_song', 'generate_rows', 'in_stream', 'separate_song', 'song_features')

log = logging.getLogger(__name__)

_DECIBEL_SCALE = 40.0
_CHUNK_SLOTS = 3072
_CLASSIC_SCALE = 10
_MAX_DELTA = MAX_DELTA
_CONTEXT_STEPS = WINDOW_STEPS
_HALF_BEAT = SUBDIVISIONS_PER_BEAT // 2
"""Grid slots in an eighth note. A gap this narrow or narrower never breaks a stream."""
_STREAM_SECONDS = 0.35
"""
Widest gap in seconds that still does not break a stream.

At a fast tempo a whole beat passes quickly. At 184 BPM a beat lasts 0.33 seconds, and a beat with
no note in the middle of a run of eighths is a skipped step to the player, not a rest. Measuring
only in beats would count it as a rest and let a jump land in the middle of the run. At 107 BPM a
beat lasts 0.56 seconds and still counts as a rest.
"""
_PRIOR_WEIGHT = 0.25
"""
How much of the metric prior to keep when ranking slots.

The prior is right about probability and wrong for ranking. It puts quarter notes far above
everything else at every point in the song, so taking the highest scoring slots fills every quarter
in the piece before it takes a single sixteenth anywhere. Charts do not work that way: they put
sixteenth runs in particular bars and leave others sparse.

Damping it lets the audio decide. Measured on one song at rating nine, the share of sixteenths and
finer goes 1.3 per cent at full weight, 6 at a half and 13 at a quarter, against 13.2 per cent for
real charts of that rating. Dropping the prior entirely overshoots to 21 per cent and starts placing
notes off the sixteenth grid altogether.
"""


def separate_song(
    separator: Separator, audio: Path, device: torch.device
) -> dict[str, NDArray[np.float32]]:
    """
    Separate a song into stems at the sample rate its features are built at.

    Parameters
    ----------
    separator : Separator
        The stem separation model.
    audio : :py:class:`~pathlib.Path`
        Audio file to read.
    device : :py:class:`~torch.device`
        Device separation runs on.

    Returns
    -------
    dict[str, :py:class:`~numpy.ndarray`]
        Mono stems keyed by name.
    """
    stems = separate(separator, audio, device)
    rate = separator.samplerate
    return {
        name: np.asarray(
            librosa.resample(samples, orig_sr=rate, target_sr=DEFAULT_SAMPLE_RATE),
            dtype=np.float32,
        )
        for name, samples in stems.items()
    }


def song_features(
    stems: Mapping[str, NDArray[np.float32]], audio: Path, timing: TimingData
) -> NDArray[np.float16]:
    """
    Build a separated song's fine-grid features.

    Parameters
    ----------
    stems : Mapping[str, :py:class:`~numpy.ndarray`]
        Stems from :py:func:`separate_song`.
    audio : :py:class:`~pathlib.Path`
        Audio file the stems were separated from.
    timing : TimingData
        Timing used to map beats onto times.

    Returns
    -------
    :py:class:`~numpy.ndarray`
        Features shaped ``(fine_slots, channels)``.
    """
    mixture, _ = librosa.load(str(audio), sr=DEFAULT_SAMPLE_RATE, mono=True)
    return fine_features(dict(stems), np.asarray(mixture, dtype=np.float32), timing)


def encode_song(
    model: ChartModel, features: NDArray[np.float16], config: GenerationConfig, device: torch.device
) -> tuple[torch.Tensor, NDArray[np.float32]]:
    """
    Encode a whole song and score every note slot.

    Long songs are encoded in windows, because attention over the full length would not fit.

    Parameters
    ----------
    model : ChartModel
        The trained model.
    features : :py:class:`~numpy.ndarray`
        Fine-grid features for the song.
    config : GenerationConfig
        Generation settings supplying the conditioning.
    device : :py:class:`~torch.device`
        Compute device.

    Returns
    -------
    tuple[:py:class:`~torch.Tensor`, :py:class:`~numpy.ndarray`]
        The encoder output for every note slot and the placement logits.
    """
    model.eval()
    note_slots = features.shape[0] // 2
    if note_slots == 0:
        # Audio shorter than two fine slots leaves nothing to chart, and the chunk loop would
        # otherwise concatenate an empty list of tensors.
        return torch.zeros((0, 0), device=device), np.zeros(0, dtype=np.float32)
    difficulty = torch.tensor([difficulty_index(config.difficulty)], device=device)
    meter = torch.tensor([min(max(config.meter, 0), MAX_METER - 1)], device=device)
    scale = torch.tensor([0 if config.scale <= _CLASSIC_SCALE else 1], device=device)
    style = torch.tensor([STYLES.index(config.style)], device=device)
    # The same note rate the slot budget is drawn from, so the encoder is told how dense the chart
    # it is being asked for will actually be.
    rate = torch.tensor([min(int(config.rate), MAX_RATE - 1)], device=device)
    encoded: list[torch.Tensor] = []
    logits = np.zeros(note_slots, dtype=np.float32)
    with (
        torch.no_grad(),
        torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'),
    ):
        for start in range(0, note_slots, _CHUNK_SLOTS):
            stop = min(start + _CHUNK_SLOTS, note_slots)
            window = features[2 * start : 2 * stop].astype(np.float32) / _DECIBEL_SCALE
            tensor = torch.from_numpy(window).unsqueeze(0).to(device)
            positions = (
                torch
                .from_numpy((np.arange(stop - start, dtype=np.int64) + start) % MEASURE_SLOTS)
                .unsqueeze(0)
                .to(device)
            )
            chunk = model.encode(tensor, difficulty, meter, scale, style, rate)
            scored = model.placement(chunk, positions, _PRIOR_WEIGHT)
            logits[start:stop] = scored[0].float().cpu().numpy()
            encoded.append(chunk[0].float())
    return torch.cat(encoded, dim=0), logits


def in_stream(gaps: tuple[int, int], seconds: tuple[float, float]) -> bool:
    """
    Tell whether a note falls inside a stream.

    A note is inside a stream when neither neighbouring gap is a rest. A gap is a rest when it is
    wider than an eighth note and also lasts longer than :py:data:`_STREAM_SECONDS`.

    Parameters
    ----------
    gaps : tuple[int, int]
        Grid slots to the previous note and to the next note.
    seconds : tuple[float, float]
        The same two gaps in seconds.

    Returns
    -------
    bool
        Whether both neighbouring gaps are too short to be a rest.
    """
    return all(
        slots <= _HALF_BEAT or length <= _STREAM_SECONDS
        for slots, length in zip(gaps, seconds, strict=True)
    )


def generate_rows(  # ruff: ignore[too-many-locals]
    model: ChartModel,
    vocabulary: Vocabulary,
    features: NDArray[np.float16],
    timing: TimingData,
    config: GenerationConfig,
    device: torch.device,
) -> list[tuple[int, list[int]]]:
    """
    Generate one chart for a song.

    Parameters
    ----------
    model : ChartModel
        The trained model.
    vocabulary : Vocabulary
        Pattern vocabulary the selection head predicts over.
    features : :py:class:`~numpy.ndarray`
        Fine-grid features for the song.
    timing : TimingData
        Timing for the song.
    config : GenerationConfig
        Generation settings.
    device : :py:class:`~torch.device`
        Compute device.

    Returns
    -------
    list[tuple[int, list[int]]]
        Grid slot and four panel codes for each generated row.
    """
    encoded, logits = encode_song(model, features, config, device)
    slots = choose_slots(logits, timing, config, mixture_loudness(features))
    if not slots:
        return []
    rng = np.random.default_rng(config.seed)

    def when(slot: int) -> float:
        """
        Return the moment a grid slot falls on, following any tempo changes.

        Parameters
        ----------
        slot : int
            Grid slot, which may sit before the start of the chart.

        Returns
        -------
        float
            Seconds into the audio.
        """
        return timing.time_at_beat(slot / SUBDIVISIONS_PER_BEAT)

    rows: list[tuple[int, list[int]]] = []
    held: dict[int, int] = {}
    budget = Budget()
    membership = panel_membership(vocabulary)
    tight = crowded(slots)
    history = [len(vocabulary)]
    past_slots: list[int] = []
    past_deltas: list[int] = []
    previous_panels: frozenset[int] = frozenset()
    # Nothing precedes the first note, so it starts a run rather than joining one. Starting the gap
    # at zero would count it as inside a run and flip the alternation, mirroring which foot is due
    # for everything that follows.
    previous_slot = slots[0] - _MAX_DELTA
    with torch.no_grad():
        for step, slot in enumerate(slots):
            past_slots.append(slot)
            past_deltas.append(min(slot - previous_slot, _MAX_DELTA))
            # The head is a causal transformer trained on long stretches of a chart. Handing it only
            # the current step would leave its attention with nothing to look at but that step, and
            # the pattern embedding is then the sole input reaching the output, so it echoes
            # whatever came before and the chart repeats one arrow forever. It has to be re-run over
            # the recent history and read at the last position.
            window = slice(max(len(past_slots) - _CONTEXT_STEPS, 0), len(past_slots))
            context = past_slots[window]
            batch = SelectionBatch(
                delta=torch.tensor([past_deltas[window]], device=device),
                position=torch.tensor(
                    [[value % MEASURE_SLOTS for value in context]], device=device
                ),
                previous=torch.tensor([history[window]], device=device),
                slots=torch.tensor([context], device=device),
            )
            scores = model.selection(encoded.unsqueeze(0), batch)[0, -1].float().cpu().numpy()
            # A hold that has run too long is ended by writing its tail. Merely forgetting it would
            # leave a head with no terminator, which makes the panel read as occupied for the rest
            # of the song and stops the file loading at all.
            _expire_holds(rows, held, slot)
            here = when(slot)
            gap = here - when(previous_slot)
            following = (
                when(slots[step + 1]) - here
                if step + 1 < len(slots)
                else when(slot + _MAX_DELTA) - here
            )
            room = min(gap, following)
            in_run = budget.enter_run(gap, when(slot + 1) - here)
            mask = permitted(
                vocabulary,
                config,
                held,
                previous_panels,
                gap,
                room,
                budget.crossed(config.crossover_share) | budget.stale(),
                busy=tight[step],
                crowded_jumps=budget.jumps_spent(config.jump_share),
                downbeat=slot % MEASURE_SLOTS == 0,
                in_stream=step + 1 < len(slots)
                and in_stream((slot - previous_slot, slots[step + 1] - slot), (gap, following)),
                overrun=budget.overrun(config.crossover_share),
                spent=budget.freezes_spent(config.holds),
            )
            token = _sample(
                scores + config.balance * panel_bias(membership, budget.usage),
                mask,
                config.temperature,
                rng,
            )
            codes = list(vocabulary.panels_of(token))
            budget.record(vocabulary.stepped_panels(token), codes, in_run=in_run)
            # Nothing releases a panel here. Slots strictly increase, so the expiry above has
            # already closed every open freeze, and with none open the mask bars a tail as an
            # orphan.
            for panel, code in enumerate(codes):
                if code in HOLD_CODES:
                    held[panel] = slot
            rows.append((slot, codes))
            history.append(token)
            previous_panels = vocabulary.stepped_panels(token)
            previous_slot = slot
    if held:
        rows.append((slots[-1] + SUBDIVISIONS_PER_BEAT, _tail_row(list(held))))
    return rows


def _expire_holds(rows: list[tuple[int, list[int]]], held: dict[int, int], slot: int) -> None:
    """
    End any hold that has run longer than a phrase.

    A hold that is merely forgotten leaves a head with no terminator, which makes its panel read as
    occupied for the rest of the song and stops the file loading at all, so the tail is written out.

    Parameters
    ----------
    rows : list[tuple[int, list[int]]]
        Rows so far, appended to in place.
    held : dict[int, int]
        Slot at which each open hold began, keyed by panel. Modified in place.
    slot : int
        Slot being decoded.
    """
    # Every freeze ends before the next note lands. A freeze only starts where there is room for it,
    # so ending it here is what keeps the other foot idle for its whole span; letting it run on is
    # what pinned a foot for two bars.
    expired = [panel for panel, began in held.items() if slot > began]
    if not expired:
        return
    finish = min(min(held[panel] for panel in expired) + HOLD_SLOTS, slot - 1)
    rows.append((finish, _tail_row(expired)))
    for panel in expired:
        del held[panel]


def _tail_row(panels: list[int]) -> list[int]:
    """
    Build a row that ends a hold on each of several panels.

    Parameters
    ----------
    panels : list[int]
        Panels whose holds should end.

    Returns
    -------
    list[int]
        Four panel codes, carrying a tail where a hold ends.
    """
    codes = [0, 0, 0, 0]
    for panel in panels:
        codes[panel] = TAIL_CODE
    return codes


def _sample(
    scores: NDArray[np.float32],
    mask: NDArray[np.bool_],
    temperature: float,
    rng: np.random.Generator,
) -> int:
    """
    Sample one pattern from the masked distribution.

    Parameters
    ----------
    scores : :py:class:`~numpy.ndarray`
        Unnormalised scores for each pattern.
    mask : :py:class:`~numpy.ndarray`
        Which patterns are permitted.
    temperature : float
        Softmax temperature.
    rng : :py:class:`~numpy.random.Generator`
        Source of randomness.

    Returns
    -------
    int
        Index of the sampled pattern.
    """
    if not mask.any():
        return int(np.argmax(scores))
    scaled = scores / max(temperature, 1e-3)
    scaled[~mask] = -np.inf
    # Subtracting the largest score leaves at least one entry at zero, so the weights always total
    # one or more and the division below is safe.
    scaled -= scaled.max()
    weights = np.exp(scaled)
    return int(rng.choice(len(weights), p=weights / weights.sum()))
