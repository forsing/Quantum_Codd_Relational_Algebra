# Quantum_Codd_Relational_Algebra 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
==================================================================
Quantum Codd Relational Algebra V1
Temporal Relational Algebra
Selection | Projection | Natural Join | Division
Quantum Relational Interference
Exact Global MAP
==================================================================

Loto 7/39

Python 3.11.13
Qiskit 1.4.4
Apple Silicon M1
16 GB RAM

Lokalna simulacija kvantnog sistema.

Matematicka adaptacija relacione algebre
Edgara F. Codda.

Bez klasicnog ML regresora.
Bez klasifikatora.
Bez matrice tezina W.
Bez projekcije Statevector -> 7 x 39.
Bez slucajnog generisanja kombinacija.
Bez mesanja istorijskih redova.
"""


import random
import math
import itertools
import heapq

from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import UnitaryGate, DiagonalGate


random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FAJLOVI
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# ================================================================
# GLOBALNA PODESAVANJA
# ================================================================

N = 39
K = 7

DATA_QUBITS = 3
TOTAL_QUBITS = 4

DIM = 1 << DATA_QUBITS

MAX_RUN = 4

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

DETAILS = False
INTERNAL_CHECKS = True

EPS = 1.0e-14
ATOL = 1.0e-9

EVALUATION_BATCH = 128


# ================================================================
# PARAMETRI RELACIONE MEMORIJE
# ================================================================

@dataclass(frozen=True)
class RelationParameters:

    width: int
    decay: float


RELATION_GRID = (

    RelationParameters(
        width=12,
        decay=0.88,
    ),

    RelationParameters(
        width=24,
        decay=0.94,
    ),

    RelationParameters(
        width=48,
        decay=0.97,
    ),

)


# ================================================================
# PARAMETRI KVANTNOG KOLA
# ================================================================

@dataclass(frozen=True)
class QuantumParameters:

    phase: float
    coupling: float


QUANTUM_GRID = tuple(

    QuantumParameters(
        phase=phase,
        coupling=coupling,
    )

    for phase in (
        0.45,
        1.20,
        2.10,
    )

    for coupling in (
        -0.25,
        -0.07,
        0.07,
        0.25,
    )

)


# ================================================================
# STRUKTURE PODATAKA
# ================================================================

@dataclass
class RelationalHistory:

    states: np.ndarray
    ordering: np.ndarray


@dataclass
class Distribution:

    order: np.ndarray
    single: np.ndarray
    endpoint: np.ndarray
    normalizer: float


@dataclass
class Prediction:

    combination: tuple
    probability: float
    log_probability: float
    examined_pairs: int


@dataclass
class Result:

    path: Path
    relation_parameters: RelationParameters
    quantum_parameters: QuantumParameters
    validation_nll: float
    test_nll: float
    prediction: Prediction
    distribution: Distribution
    history_size: int


# ================================================================
# POMOCNE FUNKCIJE
# ================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(
        int(number)
        for number in combination
    )

    if not values:
        return 0

    longest = 1
    current = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1
        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(
    combination,
    next_constraint=True,
):

    require(
        len(combination) == K,
        "Kombinacija nema sedam brojeva."
    )

    require(
        len(set(combination)) == K,
        "Kombinacija sadrzi duplikate."
    )

    require(
        min(combination) >= 1
        and max(combination) <= N,
        "Kombinacija je van opsega 1-39."
    )

    if next_constraint:

        require(
            maximum_run(combination) <= MAX_RUN,
            "NEXT ima vise od cetiri uzastopna broja."
        )


def normalized_rows(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    norms = np.linalg.norm(
        values,
        axis=-1,
        keepdims=True,
    )

    require(
        np.all(
            np.isfinite(norms)
        )
        and np.all(
            norms > EPS
        ),
        "Neispravna norma relacionog stanja."
    )

    return values / norms


# ================================================================
# UCITAVANJE CSV
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Nedostaje CSV: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = (
                line.replace(",", " ")
                .replace(";", " ")
                .replace("\t", " ")
                .replace('"', "")
            )

            tokens = line.split()

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva."
                )

            try:

                numbers = tuple(
                    int(token)
                    for token in tokens
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj van opsega."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= 100,
        "Nedovoljno istorijskih kola."
    )

    return draws


def make_indicators(draws):

    indicators = np.zeros(
        (len(draws), N),
        dtype=np.bool_,
    )

    indicators[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = True

    require(
        np.all(
            np.sum(
                indicators,
                axis=1,
            ) == K
        ),
        "Neispravna reprezentacija istorijskih kola."
    )

    return indicators


# ================================================================
# CODDOVA RELACIONA ALGEBRA
# ================================================================

"""
Osnovna istorijska relacija:

D(t,x)

Broj x pripada kolu t.

Relacija uzastopnih kola:

R(t,x,y)

R(t,x,y) postoji ako:

D(t-1,x)
i
D(t,y)

Svaki istorijski prelaz daje 49 uredjenih
relacionih veza.

Za poznato kolo t koristimo dve relacije:

R_old(a,b)
R_new(b,c)

R_old obuhvata stariji vremenski interval.
R_new obuhvata noviji vremenski interval.

Natural Join:

J(a,b,c) =
    R_old(a,b)
    JOIN
    R_new(b,c)

Posredni broj b povezuje istorijski izvor a
sa kandidatom c.

Vremenski intervali se ne preklapaju
u indeksima prelaza.
"""


# ================================================================
# TABELA RELACIONOG DELJENJA
# ================================================================

"""
Za trenutno poznatu sedmorku S:

support(b) =
    broj elemenata a iz S
    za koje postoji R_old(a,b)

support moze biti od 0 do 7.

Ako je support(b) = 7, posrednik b pripada
rezultatu relacione operacije:

R_old DIVIDE S

Prosirenje na sve podskupove:

Za red j, broj podskupova velicine j
koji podrzavaju posrednika b je:

C(support(b), j)

Normalizovani doprinos:

C(support(b),j) / C(7,j)
"""


def build_division_table():

    table = np.zeros(
        (DIM, DIM),
        dtype=np.float64,
    )

    for support in range(DIM):

        for degree in range(DIM):

            if degree <= support:

                table[
                    support,
                    degree,
                ] = (
                    math.comb(
                        support,
                        degree,
                    )
                    / math.comb(
                        K,
                        degree,
                    )
                )

    return table


DIVISION_TABLE = (
    build_division_table()
)


# ================================================================
# VREMENSKA RELACIONA MEMORIJA
# ================================================================

class CoddTemporalRelations:

    def __init__(
        self,
        indicators,
        parameters,
    ):

        self.indicators = indicators

        self.parameters = parameters

        self.width = int(
            parameters.width
        )

        self.decay = float(
            parameters.decay
        )

        require(
            self.width >= 1,
            "Neispravna sirina relacione memorije."
        )

        require(
            0.0 < self.decay <= 1.0,
            "Neispravan faktor vremenske memorije."
        )

        self.old_stamp = np.full(
            (N, N),
            -1,
            dtype=np.int32,
        )

        self.new_stamp = np.full(
            (N, N),
            -1,
            dtype=np.int32,
        )

        self.previous_state = None

    def insert_transition(
        self,
        target,
        index,
    ):

        if index < 1:
            return

        source = np.flatnonzero(
            self.indicators[index - 1]
        )

        destination = np.flatnonzero(
            self.indicators[index]
        )

        target[
            np.ix_(
                source,
                destination,
            )
        ] = index

    def update_relations(
        self,
        index,
    ):

        # Najnoviji poznati prelaz.

        self.insert_transition(
            self.new_stamp,
            index,
        )

        # Prelaz koji napusta noviji interval
        # ulazi u stariji interval.

        older_transition = (
            index - self.width
        )

        self.insert_transition(
            self.old_stamp,
            older_transition,
        )

    def selection(
        self,
        index,
    ):

        old_end = (
            index - self.width
        )

        old_start = max(
            1,
            index - 2 * self.width + 1,
        )

        new_start = max(
            1,
            index - self.width + 1,
        )

        old_relation = (
            (self.old_stamp >= old_start)
            & (self.old_stamp <= old_end)
        )

        new_relation = (
            (self.new_stamp >= new_start)
            & (self.new_stamp <= index)
        )

        return (
            old_relation,
            new_relation,
        )

    def temporal_weights(
        self,
        stamps,
        relation,
        end,
    ):

        weights = np.zeros(
            stamps.shape,
            dtype=np.float64,
        )

        if np.any(relation):

            ages = (
                end
                - stamps[relation]
            )

            weights[relation] = np.power(
                self.decay,
                ages,
            )

        return weights

    def relational_state(
        self,
        index,
    ):

        self.update_relations(
            index
        )

        old_relation, new_relation = (
            self.selection(
                index
            )
        )

        selected = np.flatnonzero(
            self.indicators[index]
        )

        # Selection i Projection.

        selected_old = old_relation[
            selected
        ]

        support = np.sum(
            selected_old,
            axis=0,
        ).astype(
            np.int64
        )

        require(
            np.all(
                support >= 0
            )
            and np.all(
                support <= K
            ),
            "Neispravna relaciona podrska."
        )

        # Relational Division.

        division = DIVISION_TABLE[
            support
        ].copy()

        old_weights = self.temporal_weights(
            self.old_stamp,
            old_relation,
            index - self.width,
        )

        new_weights = self.temporal_weights(
            self.new_stamp,
            new_relation,
            index,
        )

        # Prosecna vremenska pouzdanost
        # prethodno izabranih relacija.

        selected_weights = old_weights[
            selected
        ]

        old_strength = (
            np.sum(
                selected_weights,
                axis=0,
            )
            / np.maximum(
                support,
                1,
            )
        )

        # Posrednici bez putanje iz izvora
        # ne ucestvuju u relacionom spajanju.

        division *= old_strength[
            :,
            None,
        ]

        # Natural Join preko zajednickog atributa b.
        #
        # rows: kandidati c
        # columns: velicine podskupova 0..7

        joined = (
            new_weights.T
            @ division
        )

        # Posebna referentna komponenta
        # obezbedjuje definisano pocetno stanje.

        joined[:, 0] += 1.0

        # Direktna projekcija trenutnog izvora
        # kroz noviju relaciju.

        direct = np.sum(
            new_weights[
                selected
            ],
            axis=0,
        )

        joined[:, 1] += (
            direct
            / math.sqrt(K)
        )

        # Signed kontrast izmedju potpune
        # i delimicne relacione podrske.

        full_division = (
            support == K
        ).astype(
            np.float64
        )

        full_paths = (
            new_weights.T
            @ (
                full_division
                * old_strength
            )
        )

        joined[:, 7] += full_paths

        # Koherentna memorija prethodnog
        # relacionog stanja.

        state = normalized_rows(
            joined
        )

        if self.previous_state is not None:

            state = normalized_rows(
                state
                + 0.35
                * self.previous_state
            )

        self.previous_state = (
            state.copy()
        )

        return state

    def encode_history(self):

        count = len(
            self.indicators
        )

        states = np.empty(
            (count, N, DIM),
            dtype=np.float64,
        )

        for index in range(count):

            states[index] = (
                self.relational_state(
                    index
                )
            )

        norms = np.sum(
            states ** 2,
            axis=2,
        )

        require(
            np.allclose(
                norms,
                1.0,
                atol=ATOL,
                rtol=0.0,
            ),
            "Relaciona stanja nisu normalizovana."
        )

        # Relacioni poredak prema doprinosu
        # podskupova razlicitih velicina.

        degrees = np.arange(
            DIM,
            dtype=np.float64,
        )

        strength = np.sum(
            states ** 2
            * degrees[None, None, :],
            axis=2,
        )

        ordering = np.argsort(
            strength,
            axis=1,
            kind="stable",
        ).astype(
            np.int16
        )

        return RelationalHistory(
            states=states,
            ordering=ordering,
        )


# ================================================================
# KVANTNA RELACIONA INTERFERENCIJA
# ================================================================

"""
Tri podatkovna kubita predstavljaju
osam nivoa relacione podrske.

Cetvrti kubit je kontrolni kubit.

Podatkovni registar:

|psi_c> predstavlja relacionu strukturu
kandidata c.

Evolucija povezuje razlicite redove
relacionog deljenja.

Kontrolisani kvantni operator omogucava
interferenciju izmedju pocetne i evoluirane
relacione reprezentacije.
"""


@lru_cache(maxsize=None)
def relational_data_circuit(phase):

    degrees = np.arange(
        DIM,
        dtype=np.float64,
    )

    profile = (
        degrees * (degrees + 1.0)
        / (K * (K + 1.0))
    )

    first_diagonal = np.exp(
        1j
        * float(phase)
        * profile
    )

    circuit = QuantumCircuit(
        DATA_QUBITS,
        name="RelationalJoin",
    )

    circuit.append(
        DiagonalGate(
            first_diagonal.tolist()
        ),
        range(DATA_QUBITS),
    )

    circuit.ry(
        float(phase) / 3.0,
        0,
    )

    circuit.ry(
        -float(phase) / 4.0,
        1,
    )

    circuit.ry(
        float(phase) / 5.0,
        2,
    )

    circuit.cx(0, 1)
    circuit.cx(1, 2)

    circuit.cp(
        float(phase) / 2.0,
        0,
        2,
    )

    circuit.cx(1, 2)
    circuit.cx(0, 1)

    second_diagonal = np.exp(
        -0.5j
        * float(phase)
        * profile[::-1]
    )

    circuit.append(
        DiagonalGate(
            second_diagonal.tolist()
        ),
        range(DATA_QUBITS),
    )

    return circuit


@lru_cache(maxsize=None)
def relational_data_operator(phase):

    operator = np.asarray(
        Operator(
            relational_data_circuit(
                float(phase)
            )
        ).data,
        dtype=np.complex128,
    )

    require(
        np.allclose(
            operator.conj().T
            @ operator,
            np.eye(DIM),
            atol=ATOL,
            rtol=0.0,
        ),
        "Relacioni propagator nije unitaran."
    )

    return operator


# ================================================================
# CETVOROKUBITNO QISKIT KOLO
# ================================================================

"""
Za ulaz |psi>:

kontrolni kubit priprema dve grane.

Prva grana ostavlja stanje nepromenjeno.

Druga grana primenjuje relacioni operator U.

Posle interferencije uslovni operator je:

T = (I + beta U) / (1 + |beta|)

Kvantni rezultat:

p = ||T |psi>||^2

Parametar beta moze biti pozitivan ili
negativan.

Time dobijamo konstruktivnu ili destruktivnu
interferenciju relacionih modova.
"""


@lru_cache(maxsize=None)
def relational_quantum_circuit(
    parameters,
):

    phase = float(
        parameters.phase
    )

    beta = float(
        parameters.coupling
    )

    data_operator = (
        relational_data_operator(
            phase
        )
    )

    controlled = np.eye(
        2 * DIM,
        dtype=np.complex128,
    )

    controlled[
        DIM:,
        DIM:,
    ] = data_operator

    angle = (
        2.0
        * math.atan(
            math.sqrt(abs(beta))
        )
    )

    circuit = QuantumCircuit(
        TOTAL_QUBITS,
        name="QuantumCodd",
    )

    ancilla = 3

    circuit.ry(
        angle,
        ancilla,
    )

    if beta < 0.0:

        circuit.z(
            ancilla
        )

    circuit.append(
        UnitaryGate(
            controlled,
            label="ControlledJoin",
        ),
        range(TOTAL_QUBITS),
    )

    circuit.ry(
        -angle,
        ancilla,
    )

    return circuit


@lru_cache(maxsize=None)
def quantum_success_operator(
    parameters,
):

    circuit = (
        relational_quantum_circuit(
            parameters
        )
    )

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    require(
        np.allclose(
            operator.conj().T
            @ operator,
            np.eye(2 * DIM),
            atol=ATOL,
            rtol=0.0,
        ),
        "Qiskit kolo nije unitarno."
    )

    success = operator[
        :DIM,
        :DIM,
    ].copy()

    failure = operator[
        DIM:,
        :DIM,
    ].copy()

    completeness = (
        success.conj().T @ success
        + failure.conj().T @ failure
    )

    require(
        np.allclose(
            completeness,
            np.eye(DIM),
            atol=ATOL,
            rtol=0.0,
        ),
        "Kvantni instrument nije kompletan."
    )

    beta = float(
        parameters.coupling
    )

    expected = (
        np.eye(DIM)
        + beta
        * relational_data_operator(
            float(parameters.phase)
        )
    ) / (
        1.0 + abs(beta)
    )

    require(
        np.allclose(
            success,
            expected,
            atol=ATOL,
            rtol=0.0,
        ),
        "Kontrolisana interferencija nije ispravna."
    )

    return success


# ================================================================
# DIREKTNA QISKIT AMPLITUDA
# ================================================================

def direct_quantum_amplitudes(
    state,
    parameters,
):

    state = np.asarray(
        state,
        dtype=np.complex128,
    )

    require(
        state.shape == (DIM,),
        "Neispravna dimenzija relacionog stanja."
    )

    require(
        abs(
            np.vdot(
                state,
                state,
            ).real - 1.0
        ) < ATOL,
        "Ulazno kvantno stanje nije normalizovano."
    )

    initial = np.zeros(
        2 * DIM,
        dtype=np.complex128,
    )

    initial[:DIM] = state

    circuit = (
        relational_quantum_circuit(
            parameters
        )
    )

    evolved = (
        Statevector(initial)
        .evolve(circuit)
    )

    amplitudes = np.asarray(
        evolved.data[:DIM],
        dtype=np.complex128,
    )

    return amplitudes


def quantum_success_probability(
    state,
    parameters,
):

    amplitudes = (
        direct_quantum_amplitudes(
            state,
            parameters,
        )
    )

    probability = float(
        np.vdot(
            amplitudes,
            amplitudes,
        ).real
    )

    require(
        0.0 < probability <= 1.0 + ATOL,
        "Neispravna kvantna verovatnoca."
    )

    return probability


# ================================================================
# RELACIONI KRAJNJI CLANOVI SEDMORKE
# ================================================================

"""
Brojevi su uredjeni prema trenutnom
relacionom stanju.

Svaka sedmorka ima jedinstven:

- prvi clan u relacionom poretku
- poslednji clan u relacionom poretku
- pet unutrasnjih clanova

Za prve i poslednje clanove pravimo
zajednicko kvantno stanje:

|J_ab> =
    (|psi_a> + |psi_b>)
    / ||psi_a + psi_b||

Faktor zajednicke relacije:

q_ab = ||T |J_ab>||^2

Pojedinacni faktor:

w_i = ||T |psi_i>||^2

Neuslovljena tezina sedmorke:

score(S) =
    q_ab
    * product_{i in S} w_i

Relacija krajnjih clanova uvodi zavisnost
koja nije prost proizvod sedam nezavisnih
izlaznih verovatnoca.
"""


@lru_cache(maxsize=None)
def endpoint_indices(
    size=N,
    count=K,
):

    left = []
    right = []

    for first in range(
        size - count + 1
    ):

        for last in range(
            first + count - 1,
            size,
        ):

            left.append(first)
            right.append(last)

    return (
        np.asarray(
            left,
            dtype=np.int32,
        ),
        np.asarray(
            right,
            dtype=np.int32,
        ),
    )


# ================================================================
# GRUPNA PRIMENA QISKIT OPERATORA
# ================================================================

def ordered_relational_states(
    states,
    ordering,
):

    rows = np.arange(
        len(states)
    )[:, None]

    return states[
        rows,
        ordering,
    ]


def quantum_factors_batch(
    states,
    ordering,
    parameters,
    count=K,
):

    ordered = ordered_relational_states(
        states,
        ordering,
    )

    size = ordered.shape[1]

    operator = quantum_success_operator(
        parameters
    )

    # Grupna primena Qiskit operatora
    # na sve relacione amplitude.

    transformed = (
        ordered.reshape(
            -1,
            DIM,
        )
        @ operator.T
    ).reshape(
        ordered.shape
    )

    single = np.sum(
        np.abs(transformed) ** 2,
        axis=2,
    )

    left, right = endpoint_indices(
        size,
        count,
    )

    # Norma zajednickog pocetnog stanja.

    inner_input = np.einsum(
        "bij,bij->bi",
        ordered[:, left, :],
        ordered[:, right, :],
        optimize=True,
    )

    denominator = (
        2.0 + 2.0 * inner_input
    )

    require(
        np.all(
            denominator > EPS
        ),
        "Zajednicko relaciono stanje ima nultu normu."
    )

    # Interferencija transformisanih amplituda.

    inner_output = np.einsum(
        "bij,bij->bi",
        transformed[:, left, :].conj(),
        transformed[:, right, :],
        optimize=True,
    ).real

    endpoint = (
        single[:, left]
        + single[:, right]
        + 2.0 * inner_output
    ) / denominator

    require(
        np.all(
            np.isfinite(single)
        )
        and np.all(
            np.isfinite(endpoint)
        ),
        "Neispravni kvantni faktori."
    )

    require(
        np.min(single) > 0.0
        and np.min(endpoint) > 0.0,
        "Nulti kvantni faktor."
    )

    require(
        np.max(single) <= 1.0 + ATOL
        and np.max(endpoint) <= 1.0 + ATOL,
        "Kvantni faktor je veci od jedan."
    )

    return (
        single,
        endpoint,
    )


# ================================================================
# EGZAKTNA NORMALIZACIJA
# ================================================================

"""
Za fiksne krajnje pozicije a i b:

Z_ab =
    q_ab
    * w_a
    * w_b
    * e_5(w_(a+1), ..., w_(b-1))

e_5 je elementarni simetricni polinom
petog stepena.

Svaka sedmorka ima tacno jedan par
krajnjih pozicija.

Ukupna normalizacija:

Z = sum_{a,b} Z_ab

Nema dvostrukog brojanja kombinacija.
"""


def interval_symmetric_batch(
    single,
    count=K,
):

    batch, size = single.shape

    interior_count = count - 2

    left, right = endpoint_indices(
        size,
        count,
    )

    endpoint_count = len(left)

    # Sume stepena na svim prefiksima.

    prefix = np.zeros(
        (
            batch,
            interior_count + 1,
            size + 1,
        ),
        dtype=np.float64,
    )

    powers = np.ones_like(
        single
    )

    for degree in range(
        1,
        interior_count + 1,
    ):

        powers *= single

        prefix[
            :,
            degree,
            1:,
        ] = np.cumsum(
            powers,
            axis=1,
        )

    # Newtonovi identiteti za elementarne
    # simetricne polinome.

    elementary = [

        np.ones(
            (batch, endpoint_count),
            dtype=np.float64,
        )

    ]

    for degree in range(
        1,
        interior_count + 1,
    ):

        current = np.zeros(
            (batch, endpoint_count),
            dtype=np.float64,
        )

        for power in range(
            1,
            degree + 1,
        ):

            interval_power = (
                prefix[
                    :,
                    power,
                    right,
                ]
                - prefix[
                    :,
                    power,
                    left + 1,
                ]
            )

            if power % 2 == 1:

                current += (
                    elementary[
                        degree - power
                    ]
                    * interval_power
                )

            else:

                current -= (
                    elementary[
                        degree - power
                    ]
                    * interval_power
                )

        current /= degree

        elementary.append(
            current
        )

    result = elementary[
        interior_count
    ]

    require(
        np.all(
            np.isfinite(result)
        ),
        "Neispravan simetricni polinom."
    )

    require(
        np.min(result) > 0.0,
        "Nepozitivan simetricni polinom."
    )

    return result


def normalization_batch(
    single,
    endpoint,
    count=K,
):

    size = single.shape[1]

    left, right = endpoint_indices(
        size,
        count,
    )

    interior = interval_symmetric_batch(
        single,
        count,
    )

    contributions = (
        endpoint
        * single[:, left]
        * single[:, right]
        * interior
    )

    normalizers = np.sum(
        contributions,
        axis=1,
    )

    require(
        np.all(
            np.isfinite(normalizers)
        )
        and np.all(
            normalizers > EPS
        ),
        "Relaciona raspodela nema ispravnu normalizaciju."
    )

    return normalizers


# ================================================================
# ISTORIJSKA POSMATRANJA
# ================================================================

@lru_cache(maxsize=None)
def endpoint_lookup(
    size=N,
    count=K,
):

    left, right = endpoint_indices(
        size,
        count,
    )

    table = np.full(
        (size, size),
        -1,
        dtype=np.int32,
    )

    table[
        left,
        right,
    ] = np.arange(
        len(left),
        dtype=np.int32,
    )

    return table


def observed_log_scores(
    single,
    endpoint,
    ordering,
    targets,
):

    batch = len(targets)

    rows = np.arange(
        batch
    )[:, None]

    ordered_targets = targets[
        rows,
        ordering,
    ]

    require(
        np.all(
            np.sum(
                ordered_targets,
                axis=1,
            ) == K
        ),
        "Istorijsko kolo nema sedam elemenata."
    )

    first = np.argmax(
        ordered_targets,
        axis=1,
    )

    last = (
        N - 1
        - np.argmax(
            ordered_targets[:, ::-1],
            axis=1,
        )
    )

    lookup = endpoint_lookup(
        N,
        K,
    )

    endpoint_ids = lookup[
        first,
        last,
    ]

    require(
        np.all(
            endpoint_ids >= 0
        ),
        "Nepoznata istorijska krajnja relacija."
    )

    log_single = np.sum(
        np.where(
            ordered_targets,
            np.log(single),
            0.0,
        ),
        axis=1,
    )

    log_endpoint = np.log(
        endpoint[
            np.arange(batch),
            endpoint_ids,
        ]
    )

    return (
        log_single
        + log_endpoint
    )


# ================================================================
# NEGATIVE LOG LIKELIHOOD
# ================================================================

def evaluate_losses(
    history,
    indicators,
    parameters,
    end,
):

    require(
        0 < end < len(indicators),
        "Neispravan broj istorijskih prelaza."
    )

    losses = np.empty(
        end,
        dtype=np.float64,
    )

    for start in range(
        0,
        end,
        EVALUATION_BATCH,
    ):

        stop = min(
            start + EVALUATION_BATCH,
            end,
        )

        states = history.states[
            start:stop
        ]

        ordering = history.ordering[
            start:stop
        ]

        # Kontekst iz kola t predvidja t+1.

        targets = indicators[
            start + 1:stop + 1
        ]

        single, endpoint = (
            quantum_factors_batch(
                states,
                ordering,
                parameters,
            )
        )

        normalizers = normalization_batch(
            single,
            endpoint,
        )

        observed = observed_log_scores(
            single,
            endpoint,
            ordering,
            targets,
        )

        current = (
            np.log(normalizers)
            - observed
        )

        require(
            np.all(
                np.isfinite(current)
            ),
            "NLL nije konacan."
        )

        require(
            np.min(current) >= -ATOL,
            "Verovatnoca istorijskog kola je veca od jedan."
        )

        losses[
            start:stop
        ] = current

    return losses


# ================================================================
# HRONOLOSKA PODELA
# ================================================================

def chronological_split(
    transition_count,
):

    train_end = int(
        transition_count
        * TRAIN_RATIO
    )

    validation_end = int(
        transition_count
        * (
            TRAIN_RATIO
            + VALID_RATIO
        )
    )

    require(
        0 < train_end
        < validation_end
        < transition_count,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end,
    )


# ================================================================
# UCENJE KVANTNIH PARAMETARA
# ================================================================

def build_loss_table(
    history,
    indicators,
    end,
):

    table = {}

    for parameters in QUANTUM_GRID:

        table[parameters] = (
            evaluate_losses(
                history,
                indicators,
                parameters,
                end,
            )
        )

    return table


def choose_quantum_parameters(
    table,
    end,
):

    best_parameters = None
    best_nll = math.inf

    for parameters, losses in table.items():

        require(
            0 < end <= len(losses),
            "Neispravan kraj treninga."
        )

        nll = float(
            np.mean(
                losses[:end]
            )
        )

        if nll < best_nll:

            best_nll = nll

            best_parameters = (
                parameters
            )

    require(
        best_parameters is not None,
        "Nisu izabrani parametri kvantnog kola."
    )

    return (
        best_parameters,
        best_nll,
    )


# ================================================================
# VALIDACIJA RELACIONE MEMORIJE
# ================================================================

def select_relation_parameters(
    indicators,
    train_end,
    validation_end,
):

    best_relation = None
    best_validation = math.inf

    available = indicators[
        :validation_end + 1
    ]

    for relation in RELATION_GRID:

        history = CoddTemporalRelations(
            available,
            relation,
        ).encode_history()

        table = build_loss_table(
            history,
            available,
            validation_end,
        )

        quantum, training_nll = (
            choose_quantum_parameters(
                table,
                train_end,
            )
        )

        validation_nll = float(
            np.mean(
                table[quantum][
                    train_end:validation_end
                ]
            )
        )

        if DETAILS:

            print(
                f"WIDTH {relation.width} | "
                f"DECAY {relation.decay:.3f} | "
                f"PHASE {quantum.phase:.3f} | "
                f"BETA {quantum.coupling:.3f} | "
                f"TRAIN {training_nll:.8f} | "
                f"VAL {validation_nll:.8f}"
            )

        if validation_nll < best_validation:

            best_validation = (
                validation_nll
            )

            best_relation = relation

        del table
        del history

    require(
        best_relation is not None,
        "Nije izabrana relaciona memorija."
    )

    return (
        best_relation,
        best_validation,
    )


# ================================================================
# NEZAVISAN TEST I ZAVRSNO UCENJE
# ================================================================

def evaluate_and_refit(
    history,
    indicators,
    validation_end,
):

    transition_count = (
        len(indicators) - 1
    )

    table = build_loss_table(
        history,
        indicators,
        transition_count,
    )

    # Parametri nezavisnog testa biraju se
    # iskljucivo pre pocetka testa.

    test_parameters, _ = (
        choose_quantum_parameters(
            table,
            validation_end,
        )
    )

    test_nll = float(
        np.mean(
            table[test_parameters][
                validation_end:
            ]
        )
    )

    # Zavrsni izbor koristi sve istorijske prelaze.

    final_parameters, final_nll = (
        choose_quantum_parameters(
            table,
            transition_count,
        )
    )

    return (
        final_parameters,
        test_nll,
        final_nll,
    )


# ================================================================
# DIREKTNA QISKIT NEXT PREDIKCIJA
# ================================================================

def build_next_distribution(
    history,
    parameters,
):

    order = history.ordering[
        -1
    ].copy()

    ordered = history.states[
        -1,
        order,
    ]

    single = np.asarray(
        [
            quantum_success_probability(
                state,
                parameters,
            )

            for state in ordered
        ],
        dtype=np.float64,
    )

    left, right = endpoint_indices(
        N,
        K,
    )

    endpoint = np.empty(
        len(left),
        dtype=np.float64,
    )

    # Svaka krajnja relacija prolazi direktno
    # kroz Qiskit kvantno kolo.

    for index, (first, last) in enumerate(
        zip(left, right)
    ):

        joint = (
            ordered[first]
            + ordered[last]
        )

        norm = float(
            np.linalg.norm(joint)
        )

        require(
            norm > EPS,
            "NEXT zajednicko stanje nema normu."
        )

        joint /= norm

        endpoint[index] = (
            quantum_success_probability(
                joint,
                parameters,
            )
        )

    # Nezavisna provera direktne i grupne evolucije.

    batch_single, batch_endpoint = (
        quantum_factors_batch(
            history.states[-1:],
            history.ordering[-1:],
            parameters,
        )
    )

    require(
        np.allclose(
            single,
            batch_single[0],
            atol=ATOL,
            rtol=0.0,
        ),
        "Pojedinacne Qiskit amplitude nisu saglasne."
    )

    require(
        np.allclose(
            endpoint,
            batch_endpoint[0],
            atol=ATOL,
            rtol=0.0,
        ),
        "Krajnje Qiskit relacije nisu saglasne."
    )

    normalizer = float(
        normalization_batch(
            single[None, :],
            endpoint[None, :],
            K,
        )[0]
    )

    return Distribution(
        order=order,
        single=single,
        endpoint=endpoint,
        normalizer=normalizer,
    )


# ================================================================
# DIREKTNA VEROVATNOCA KOMBINACIJE
# ================================================================

def combination_probability(
    distribution,
    combination,
    count=K,
):

    size = len(
        distribution.order
    )

    inverse = np.empty(
        size,
        dtype=np.int64,
    )

    inverse[
        distribution.order
    ] = np.arange(size)

    selected_numbers = (
        np.asarray(
            combination,
            dtype=np.int64,
        ) - 1
    )

    positions = np.sort(
        inverse[
            selected_numbers
        ]
    )

    require(
        len(positions) == count,
        "Pogresna kardinalnost kombinacije."
    )

    lookup = endpoint_lookup(
        size,
        count,
    )

    endpoint_id = int(
        lookup[
            positions[0],
            positions[-1],
        ]
    )

    require(
        endpoint_id >= 0,
        "Nepostojeca krajnja relacija."
    )

    score = (
        distribution.endpoint[
            endpoint_id
        ]
        * np.prod(
            distribution.single[
                positions
            ]
        )
    )

    return float(
        score
        / distribution.normalizer
    )


# ================================================================
# EGZAKTNI GLOBALNI MAP
# ================================================================

"""
Za svaki dozvoljeni par krajnjih pozicija:

a,b

njihov kvantni doprinos je fiksiran.

Potrebno je izabrati jos pet brojeva iz
unutrasnjih pozicija.

Najveca moguca vrednost bez ogranicenja
dobija se uzimanjem pet najvecih lokalnih
kvantnih faktora.

To je egzaktna gornja granica.

Ako takav izbor ima nedozvoljeni uzastopni
niz, dinamicko programiranje pronalazi
najbolji dozvoljeni izbor za tu relaciju.

Postupak se ponavlja prema opadajucoj
gornjoj granici.

Nijedna legalna sedmorka nije izostavljena
iz prostora mogucih resenja.
"""


def endpoint_upper_bounds(
    distribution,
    count=K,
):

    size = len(
        distribution.order
    )

    left, right = endpoint_indices(
        size,
        count,
    )

    interior_count = count - 2

    logs = np.log(
        distribution.single
    )

    heap = []

    for index, (first, last) in enumerate(
        zip(left, right)
    ):

        first = int(first)
        last = int(last)

        interior = np.arange(
            first + 1,
            last,
            dtype=np.int64,
        )

        interior_logs = logs[
            interior
        ]

        best_positions = np.argsort(
            -interior_logs,
            kind="stable",
        )[:interior_count]

        selected = interior[
            best_positions
        ]

        upper = float(
            math.log(
                distribution.endpoint[index]
            )
            + logs[first]
            + logs[last]
            + np.sum(
                logs[selected]
            )
        )

        heapq.heappush(
            heap,
            (
                -upper,
                index,
                first,
                last,
                tuple(
                    int(value)
                    for value in selected
                ),
            ),
        )

    return heap


# ================================================================
# DINAMICKO PROGRAMIRANJE ZA FIKSIRANE KRAJNJE CLANOVE
# ================================================================

def constrained_interior(
    distribution,
    first,
    last,
    count=K,
    max_run=MAX_RUN,
):

    size = len(
        distribution.order
    )

    position_of_number = np.empty(
        size,
        dtype=np.int64,
    )

    position_of_number[
        distribution.order
    ] = np.arange(size)

    logs = np.log(
        distribution.single
    )

    # Stanje:
    # (broj izabranih, trenutni uzastopni niz)
    #
    # Vrednost:
    # (logaritamski rezultat, kombinacija)

    states = {
        (0, 0): (
            0.0,
            (),
        )
    }

    def update(
        destination,
        key,
        score,
        combination,
    ):

        previous = destination.get(
            key
        )

        if (
            previous is None
            or score > previous[0]
            or (
                score == previous[0]
                and combination < previous[1]
            )
        ):

            destination[key] = (
                score,
                combination,
            )

    for number_index in range(size):

        position = int(
            position_of_number[
                number_index
            ]
        )

        mandatory = (
            position == first
            or position == last
        )

        allowed = (
            first <= position <= last
        )

        next_states = {}

        for key, value in states.items():

            selected, run = key

            score, combination = value

            # Preskakanje broja.

            if not mandatory:

                update(
                    next_states,
                    (
                        selected,
                        0,
                    ),
                    score,
                    combination,
                )

            # Uzimanje broja.

            if (
                allowed
                and selected < count
                and run < max_run
            ):

                update(
                    next_states,
                    (
                        selected + 1,
                        run + 1,
                    ),
                    score + float(
                        logs[position]
                    ),
                    combination
                    + (number_index + 1,),
                )

        states = next_states

        if not states:
            return None

    best_score = -math.inf
    best_combination = None

    for key, value in states.items():

        selected, run = key

        if selected != count:
            continue

        score, combination = value

        if (
            score > best_score
            or (
                score == best_score
                and (
                    best_combination is None
                    or combination < best_combination
                )
            )
        ):

            best_score = score
            best_combination = combination

    if best_combination is None:
        return None

    return (
        best_score,
        best_combination,
    )


# ================================================================
# GLOBALNI MAKSIMUM SVIH KRAJNJIH RELACIJA
# ================================================================

def exact_global_map(
    distribution,
    count=K,
    max_run=MAX_RUN,
):

    heap = endpoint_upper_bounds(
        distribution,
        count,
    )

    best_score = -math.inf
    best_combination = None

    examined = 0

    while heap:

        (
            negative_upper,
            endpoint_id,
            first,
            last,
            interior,
        ) = heapq.heappop(
            heap
        )

        upper = (
            -negative_upper
        )

        if (
            best_combination is not None
            and upper < best_score - 1.0e-12
        ):

            break

        examined += 1

        positions = (
            (first,)
            + interior
            + (last,)
        )

        candidate = tuple(
            sorted(
                int(
                    distribution.order[
                        position
                    ]
                ) + 1

                for position in positions
            )
        )

        if maximum_run(candidate) <= max_run:

            score = upper

        else:

            constrained = (
                constrained_interior(
                    distribution,
                    first,
                    last,
                    count,
                    max_run,
                )
            )

            if constrained is None:
                continue

            local_score, candidate = (
                constrained
            )

            score = (
                local_score
                + math.log(
                    distribution.endpoint[
                        endpoint_id
                    ]
                )
            )

        require(
            score <= upper + 1.0e-10,
            "Resenje prelazi dozvoljenu gornju granicu."
        )

        if (
            score > best_score
            or (
                score == best_score
                and (
                    best_combination is None
                    or candidate < best_combination
                )
            )
        ):

            best_score = score
            best_combination = candidate

    require(
        best_combination is not None,
        "Globalni MAP nema dozvoljeno resenje."
    )

    require(
        len(best_combination) == count,
        "MAP nema trazenu kardinalnost."
    )

    require(
        maximum_run(best_combination)
        <= max_run,
        "MAP ima nedozvoljen uzastopni niz."
    )

    if (
        len(distribution.order) == N
        and count == K
    ):

        verify_combination(
            best_combination
        )

    log_probability = (
        best_score
        - math.log(
            distribution.normalizer
        )
    )

    probability = math.exp(
        log_probability
    )

    reference = combination_probability(
        distribution,
        best_combination,
        count,
    )

    require(
        math.isclose(
            probability,
            reference,
            rel_tol=1.0e-9,
            abs_tol=1.0e-15,
        ),
        "Direktna verovatnoca i globalni MAP nisu saglasni."
    )

    require(
        0.0 < probability <= 1.0 + ATOL,
        "Neispravna NEXT verovatnoca."
    )

    return Prediction(
        combination=best_combination,
        probability=probability,
        log_probability=log_probability,
        examined_pairs=examined,
    )


# ================================================================
# INTERNA PROVERA RELACIONOG DELJENJA
# ================================================================

def check_relational_division():

    source = tuple(
        range(K)
    )

    for support in range(DIM):

        connected = set(
            range(support)
        )

        for degree in range(DIM):

            subsets = list(
                itertools.combinations(
                    source,
                    degree,
                )
            )

            matched = sum(

                1

                for subset in subsets

                if set(subset).issubset(
                    connected
                )
            )

            reference = (
                matched
                / len(subsets)
            )

            require(
                abs(
                    DIVISION_TABLE[
                        support,
                        degree,
                    ]
                    - reference
                ) < ATOL,
                "Relaciono deljenje nije ispravno."
            )

    require(
        DIVISION_TABLE[7, 7] == 1.0,
        "Potpuno relaciono deljenje nije ispravno."
    )

    require(
        np.all(
            DIVISION_TABLE[:7, 7]
            == 0.0
        ),
        "Nepotpuna podrska je prosla potpuno deljenje."
    )


# ================================================================
# INTERNA PROVERA NATURAL JOIN
# ================================================================

def check_natural_join():

    first_relation = np.asarray(
        [
            [1, 0, 1, 0],
            [0, 1, 1, 0],
            [1, 1, 0, 0],
        ],
        dtype=np.float64,
    )

    second_relation = np.asarray(
        [
            [0, 1, 0],
            [1, 0, 1],
            [1, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )

    joined = (
        first_relation
        @ second_relation
    )

    reference = np.zeros(
        (3, 3),
        dtype=np.float64,
    )

    for source in range(3):

        for bridge in range(4):

            for destination in range(3):

                if (
                    first_relation[
                        source,
                        bridge,
                    ]
                    and second_relation[
                        bridge,
                        destination,
                    ]
                ):

                    reference[
                        source,
                        destination,
                    ] += 1.0

    require(
        np.array_equal(
            joined,
            reference,
        ),
        "Natural Join nije saglasan sa direktnim relacijama."
    )


# ================================================================
# INTERNA PROVERA QISKIT INTERFERENCIJE
# ================================================================

def check_quantum_interference():

    coordinates = np.arange(
        1,
        DIM + 1,
        dtype=np.float64,
    )

    state = (
        1.0
        + np.sin(
            coordinates * 0.71
        )
    )

    state /= np.linalg.norm(
        state
    )

    for parameters in QUANTUM_GRID:

        operator = quantum_success_operator(
            parameters
        )

        direct = direct_quantum_amplitudes(
            state,
            parameters,
        )

        reference = operator @ state

        require(
            np.allclose(
                direct,
                reference,
                atol=ATOL,
                rtol=0.0,
            ),
            "Direktna Qiskit interferencija nije saglasna."
        )

        probability = float(
            np.sum(
                np.abs(direct) ** 2
            )
        )

        require(
            0.0 < probability <= 1.0 + ATOL,
            "Interna kvantna verovatnoca nije ispravna."
        )

    neutral = QuantumParameters(
        phase=1.20,
        coupling=0.0,
    )

    probability = (
        quantum_success_probability(
            state,
            neutral,
        )
    )

    require(
        abs(
            probability - 1.0
        ) < ATOL,
        "Nulto sprezanje nije vratilo pocetno stanje."
    )


# ================================================================
# INTERNA PROVERA NORMALIZACIJE I MAP
# ================================================================

def check_exact_distribution():

    size = 13
    count = 5
    max_run = 3

    coordinates = np.arange(
        size * DIM,
        dtype=np.float64,
    ).reshape(
        size,
        DIM,
    )

    states = (
        1.2
        + np.sin(
            coordinates * 0.371
        )
        + 0.15
        * np.cos(
            coordinates * 0.923
        )
    )

    states = normalized_rows(
        states
    )

    ordering = np.asarray(
        [
            5, 1, 8, 3, 11, 0, 7,
            4, 12, 2, 10, 6, 9,
        ],
        dtype=np.int64,
    )

    parameters = QuantumParameters(
        phase=1.20,
        coupling=-0.25,
    )

    single, endpoint = (
        quantum_factors_batch(
            states[None, :, :],
            ordering[None, :],
            parameters,
            count=count,
        )
    )

    normalizer = float(
        normalization_batch(
            single,
            endpoint,
            count=count,
        )[0]
    )

    distribution = Distribution(
        order=ordering,
        single=single[0],
        endpoint=endpoint[0],
        normalizer=normalizer,
    )

    total_probability = 0.0
    brute_maximum = -math.inf

    for combination in itertools.combinations(
        range(1, size + 1),
        count,
    ):

        probability = (
            combination_probability(
                distribution,
                combination,
                count=count,
            )
        )

        total_probability += probability

        if (
            maximum_run(combination)
            <= max_run
        ):

            brute_maximum = max(
                brute_maximum,
                probability,
            )

    require(
        abs(
            total_probability - 1.0
        ) < 1.0e-8,
        "Relaciona normalizacija nije egzaktna."
    )

    prediction = exact_global_map(
        distribution,
        count=count,
        max_run=max_run,
    )

    require(
        math.isclose(
            prediction.probability,
            brute_maximum,
            rel_tol=1.0e-8,
            abs_tol=1.0e-13,
        ),
        "Globalni MAP nije jednak potpunoj pretrazi."
    )


# ================================================================
# INTERNA PROVERA GRANICNOG SLUCAJA
# ================================================================

def check_symmetric_boundary():

    left, right = endpoint_indices(
        N,
        K,
    )

    single = np.ones(
        (1, N),
        dtype=np.float64,
    )

    endpoint = np.ones(
        (1, len(left)),
        dtype=np.float64,
    )

    normalizer = float(
        normalization_batch(
            single,
            endpoint,
            K,
        )[0]
    )

    require(
        math.isclose(
            normalizer,
            TOTAL_COMBINATIONS,
            rel_tol=1.0e-10,
            abs_tol=1.0e-7,
        ),
        "Broj kombinacija nije pravilno normalizovan."
    )

    direct_count = sum(

        math.comb(
            int(last - first - 1),
            K - 2,
        )

        for first, last in zip(
            left,
            right,
        )
    )

    require(
        direct_count == TOTAL_COMBINATIONS,
        "Krajnje relacije ne pokrivaju sve sedmorke."
    )


# ================================================================
# INTERNA PROVERA HRONOLOGIJE
# ================================================================

def check_chronology():

    draws = np.asarray(
        [
            [1, 5, 9, 14, 21, 26, 39],
            [2, 6, 10, 15, 22, 27, 38],
            [3, 7, 11, 16, 23, 28, 37],
            [4, 8, 12, 17, 24, 29, 36],
            [5, 9, 13, 18, 25, 30, 35],
            [6, 10, 14, 19, 26, 31, 34],
            [1, 7, 15, 21, 28, 32, 39],
        ],
        dtype=np.int64,
    )

    indicators = make_indicators(
        draws
    )

    parameters = RelationParameters(
        width=2,
        decay=0.85,
    )

    complete = CoddTemporalRelations(
        indicators,
        parameters,
    ).encode_history()

    for end in range(
        1,
        len(indicators) + 1,
    ):

        prefix = CoddTemporalRelations(
            indicators[:end],
            parameters,
        ).encode_history()

        require(
            np.allclose(
                prefix.states,
                complete.states[:end],
                atol=ATOL,
                rtol=0.0,
            ),
            "Buduca kola menjaju ranije relacione amplitude."
        )

        require(
            np.array_equal(
                prefix.ordering,
                complete.ordering[:end],
            ),
            "Buduca kola menjaju raniji relacioni poredak."
        )


# ================================================================
# INTERNE PROVERE
# ================================================================

def run_internal_checks():

    check_relational_division()

    check_natural_join()

    check_quantum_interference()

    check_symmetric_boundary()

    check_exact_distribution()

    check_chronology()

    if DETAILS:

        print(
            "INTERNE PROVERE | OK"
        )


# ================================================================
# OBRADA JEDNOG CSV FAJLA
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    indicators = make_indicators(
        draws
    )

    transition_count = (
        len(draws) - 1
    )

    train_end, validation_end = (
        chronological_split(
            transition_count
        )
    )

    # ------------------------------------------------------------
    # 1. Hronoloska validacija relacionih parametara.
    # ------------------------------------------------------------

    relation, validation_nll = (
        select_relation_parameters(
            indicators,
            train_end,
            validation_end,
        )
    )

    # ------------------------------------------------------------
    # 2. Relaciona reprezentacija kompletne istorije.
    # ------------------------------------------------------------

    history = CoddTemporalRelations(
        indicators,
        relation,
    ).encode_history()

    require(
        len(history.states) - 1
        == transition_count,
        "Nisu obradjeni svi istorijski prelazi."
    )

    # ------------------------------------------------------------
    # 3. Nezavisan test i zavrsno ucenje.
    # ------------------------------------------------------------

    (
        final_quantum,
        test_nll,
        final_nll,
    ) = evaluate_and_refit(
        history,
        indicators,
        validation_end,
    )

    # ------------------------------------------------------------
    # 4. Direktna Qiskit NEXT predikcija.
    # ------------------------------------------------------------

    distribution = (
        build_next_distribution(
            history,
            final_quantum,
        )
    )

    # ------------------------------------------------------------
    # 5. Egzaktni globalni maksimum.
    # ------------------------------------------------------------

    prediction = exact_global_map(
        distribution
    )

    if DETAILS:

        print(
            f"ISTORIJA    | {len(draws)}"
        )

        print(
            f"PRELAZI     | {transition_count}"
        )

        print(
            f"WIDTH       | {relation.width}"
        )

        print(
            f"DECAY       | {relation.decay:.6f}"
        )

        print(
            f"PHASE       | {final_quantum.phase:.6f}"
        )

        print(
            f"COUPLING    | {final_quantum.coupling:.6f}"
        )

        print(
            f"FINAL NLL   | {final_nll:.8f}"
        )

        print(
            f"NORMALIZER  | {distribution.normalizer:.12e}"
        )

        print(
            f"MAP PAIRS   | {prediction.examined_pairs}"
        )

        print(
            f"P(NEXT)     | {prediction.probability:.12e}"
        )

    return Result(
        path=path,
        relation_parameters=relation,
        quantum_parameters=final_quantum,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        distribution=distribution,
        history_size=len(draws),
    )


# ================================================================
# PROVERA ISTIH NEXT REZULTATA
# ================================================================

def check_identical_predictions(results):

    for first, second in itertools.combinations(
        results,
        2,
    ):

        if (
            first.prediction.combination
            != second.prediction.combination
        ):

            continue

        distribution_a = (
            first.distribution
        )

        distribution_b = (
            second.distribution
        )

        same_order = np.array_equal(
            distribution_a.order,
            distribution_b.order,
        )

        same_single = np.allclose(
            distribution_a.single,
            distribution_b.single,
            atol=1.0e-12,
            rtol=1.0e-10,
        )

        same_endpoint = np.allclose(
            distribution_a.endpoint,
            distribution_b.endpoint,
            atol=1.0e-12,
            rtol=1.0e-10,
        )

        print()

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(
            first.path.name
        )

        print(
            second.path.name
        )

        if (
            same_order
            and same_single
            and same_endpoint
        ):

            print(
                "UPOZORENJE | Jednake relacione reprezentacije."
            )

            print(
                "Proveriti ulaze i mogucu degeneraciju."
            )

        else:

            print(
                "Razlicite relacione reprezentacije daju isti MAP."
            )

        if DETAILS:

            print(
                f"ISTORIJA A | {first.history_size}"
            )

            print(
                f"ISTORIJA B | {second.history_size}"
            )

            print(
                f"P NEXT A   | {first.prediction.probability:.12e}"
            )

            print(
                f"P NEXT B   | {second.prediction.probability:.12e}"
            )


# ================================================================
# ISPIS
# ================================================================

def print_header():

    print("=" * 66)

    print(
        "Quantum Codd Relational Algebra V1"
    )

    print(
        "Selection | Projection | Natural Join | Division"
    )

    print(
        "Qiskit 4 Qubits | Temporal Relational Interference"
    )

    print(
        "Exact Relational Normalization | Exact Global MAP"
    )

    print("=" * 66)


def print_result(result):

    print()

    print(
        result.path.name
    )

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | "
        f"{format_combination(result.prediction.combination)}"
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_identical_predictions(
        results
    )

    print()

    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Codd Relational Algebra V1
Selection | Projection | Natural Join | Division
Qiskit 4 Qubits | Temporal Relational Interference
Exact Relational Normalization | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54864517
TEST       | NLL 16.54845452
NEXT       | 06 11 14 22 32 35 36

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.54811553
TEST       | NLL 16.54860870
NEXT       | 02 04 09 21 28 31 35

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54842886
TEST       | NLL 16.54864194
NEXT       | 08 17 24 29 30 35 36

==================================================================
"""



"""
Edgar F. Codd je tvorac relacionog modela podataka. Originalni rad, 1970.

Za NEXT koristim njegovu relacionu algebru.
- Selection — izdvajanje istorijskih relacija prema trenutnom stanju.
- Projection — izdvajanje relevantnih zavisnosti između brojeva.
- Natural Join — povezivanje relacija iz različitih kola preko zajedničkih elemenata.
- Relational Division — otkrivanje kandidata koji zadovoljavaju više istovremenih relacija.
- Quantum Interference — koherentno objedinjavanje različitih relacionih putanja.
- NEXT — zajednička raspodela sa egzaktnim globalnim MAP maksimumom.
Predviđanje preko kompozicije vremenskih relacija između uzastopnih kola.

Quantum bez klasičnog ML modela.

Vremenske relacije se spajaju preko posrednih brojeva. Qiskit iz tih putanja računa amplitude za sedmorke.

Svaka sedmorka ima jedinstven par krajnjih članova u poretku koji model izračuna iz istorije. 
To omogućava da se verovatnoće saberu bez dvostrukog brojanja. 
Ugrađujem i proveru na manjem skupu gde program može direktno da ispita svaku sedmorku.


- Relaciona algebra Edgara F. Codda.
- Selection, Projection, Natural Join i Relational Division.
- Vremenske relacije između istorijskih kola.
- Qiskit sa 4 kubita i kontrolisanom interferencijom.
- Zajednička raspodela sedam brojeva.
- Egzaktna normalizacija i globalni MAP.

Bez klasičnog ML prediktora. 
Klasični deo priprema relacije, bira parametre kvantnog kola i obavlja kombinatorno dekodiranje.


Qiskit obrađuje relacione putanje i zajednička stanja kandidata. 
Svih 15.380.937 sedmorki obuhvaćeno je normalizacijom bez dvostrukog brojanja.

Pregledao sam konstrukciju relacija, normalizaciju, hronološke indekse i MAP algoritam. 
"""
