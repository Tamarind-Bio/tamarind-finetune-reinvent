"""Generate REINVENT4 TOML configuration files from user settings.

Vendored from tamarind-utils at 902329d6fde8543587ff656785029af3b68cfbf8, file inputs_utils/reinvent_finetune.py
(the REINVENT4 TOML generator of the built-in reinvent-finetune tool). Kept as it was, including its allow-lists and
injection hardening. Changes, all listed in README "Differences from the built-in tool":
  * TamarindInputError is defined here (the original imports it from the private utils package);
  * PRIOR_DIR and the work dir come from the environment (the priors are baked at /opt/reinvent/priors);
  * the TOML `device` can be overridden with REINVENT_DEVICE (default cuda:0, as before) for CPU smoke tests;
  * generate_staged_learning_toml / generate_tl_toml take `responder_endpoint` and add a [responder] section, the
    native REINVENT channel that train.py listens on to report metrics;
  * the TL TOML saves and validates every epoch (TL_SAVE_EVERY_N_EPOCHS = 1, was 2) so every epoch has a val/nll
    and a checkpoint;
  * generate_scoring_toml is not vendored (this tool only trains).
The Tamarind-only chemspace hook of the wrapper is not carried either.
"""
import csv
import json
import math
import os
import random
import re


class TamarindInputError(ValueError):
    """A user input the tool cannot run with. The message is shown to the user as is."""


PRIOR_DIR = os.environ.get("REINVENT_PRIOR_DIR", "/opt/reinvent/priors")
WORK_DIR = "/app/out/reinvent"
DEVICE = os.environ.get("REINVENT_DEVICE", "cuda:0")
TL_SAVE_EVERY_N_EPOCHS = 1  # the built-in tool used 2


def _work_dir():
    """The job's own folder (train.py sets TAMARIND_JOB_DIR to it), else WORK_DIR. Read per call."""
    return os.environ.get("TAMARIND_JOB_DIR") or WORK_DIR


PRIOR_MAP = {
    "reinvent": "reinvent.prior",
    "mol2mol": "mol2mol_medium_similarity.prior",
    "libinvent": "libinvent.prior",
    "linkinvent": "linkinvent.prior",
    "pepinvent": "pepinvent.prior",
}

# PubChem-trained priors from the REINVENT4 prior-model release (Zenodo record 20701824),
# selected with priorVariant="pubchem". LibInvent/LinkInvent here are the transformer models.
PUBCHEM_PRIOR_MAP = {
    "reinvent": "reinvent_pubchem.prior",
    "mol2mol": "pubchem_ecfp4_with_count_with_rank_reinvent4_dict_voc.prior",
    "libinvent": "libinvent_transformer_pubchem.prior",
    "linkinvent": "linkinvent_transformer_pubchem.prior",
}

PRIOR_VARIANTS = {"standard", "pubchem"}


def resolve_prior(model_type, variant=None):
    """Absolute path of the baked prior for (modelType, priorVariant)."""
    model_type = model_type or "reinvent"
    variant = variant or "standard"
    if variant not in PRIOR_VARIANTS:
        raise TamarindInputError(f"REINVENT: unsupported prior variant {variant!r}.")
    table = PRIOR_MAP if variant == "standard" else PUBCHEM_PRIOR_MAP
    if model_type not in table:
        raise TamarindInputError(
            f"REINVENT: no {variant} prior is available for model type {model_type!r}.")
    return os.path.join(PRIOR_DIR, table[model_type])


def uses_transformer_sampling(model_type, variant=None):
    """True when the prior is a transformer, which honours sample_strategy/temperature."""
    if model_type in ("mol2mol", "pepinvent"):
        return True
    return (variant or "standard") == "pubchem" and model_type in ("libinvent", "linkinvent")

# Model types that require a smiles_file in RL parameters
SMILES_REQUIRED_MODELS = {"mol2mol", "libinvent", "linkinvent", "pepinvent"}

DEFAULT_SMARTS = (
    '"[*;r8]", "[*;r9]", "[*;r10]", "[*;r11]", "[*;r12]", "[*;r13]", '
    '"[*;r14]", "[*;r15]", "[*;r16]", "[*;r17]", "[#8][#8]", "[#6;+]", '
    '"[#16][#16]", "[#7;!n][S;!$(S(=O)=O)]", "[#7;!n][#7;!n]", "C#C", '
    '"C(=[O,S])[O,S]", "[#7;!n][C;!$(C(=[O,N])[N,O])][#16;!s]", '
    '"[#7;!n][C;!$(C(=[O,N])[N,O])][#7;!n]", '
    '"[#7;!n][C;!$(C(=[O,N])[N,O])][#8;!o]", '
    '"[#8;!o][C;!$(C(=[O,N])[N,O])][#16;!s]", '
    '"[#8;!o][C;!$(C(=[O,N])[N,O])][#8;!o]", '
    '"[#16;!s][C;!$(C(=[O,N])[N,O])][#16;!s]"'
)

# Scoring config is tenant-controlled and is run verbatim by the REINVENT worker, so
# every component type is allowlisted. Command-executing components (ExternalProcess and
# friends) are NEVER permitted here: they would let a caller run arbitrary shell in the
# worker. Types with bespoke param handling below plus the generic RDKit descriptors.
SPECIAL_COMPONENT_TYPES = {
    "custom_alerts",
    "TanimotoSimilarity",
    "PathFPSimilarity",
    "GroupCount",
    "MatchingSubstructure",
    "RDKitDescriptors",
}
# Canonical REINVENT4 component names, matching exactly what the website's
# ReinventStagesEditor emits as each component `type` (used verbatim as the TOML name).
GENERIC_COMPONENT_TYPES = {
    "QED", "MolecularWeight", "SlogP", "TPSA", "GraphLength",
    "NumAtomStereoCenters", "NumRings", "NumAromaticRings", "NumAliphaticRings",
    "NumRotBond", "HBondDonors", "HBondAcceptors", "NumHeavyAtoms", "NumHeteroAtoms",
    "Csp3", "LargestRingSize", "MolVolume", "SAScore",
}
ALLOWED_COMPONENT_TYPES = SPECIAL_COMPONENT_TYPES | GENERIC_COMPONENT_TYPES

# Hard block regardless of any future allowlist edit: these execute code / spawn processes.
PROHIBITED_COMPONENT_TYPES = {"ExternalProcess", "ExternalCommand", "ExternalModel"}

# "none" is a selectable option meaning "no transform"; it maps to an omitted transform table.
ALLOWED_TRANSFORMS = {
    "none", "sigmoid", "double_sigmoid", "left_step", "right_step", "step",
    "reverse_sigmoid", "exponential_decay", "symmetric_exponential_decay",
}

# REINVENT only accepts a component as a hard filter when its transform is a step function.
FILTER_TRANSFORMS = {"left_step", "right_step", "step"}

SIMILARITY_AGGREGATIONS = {"max", "mean", "min"}

# An RDKit descriptor name (rdkit.Chem.Descriptors); REINVENT resolves it case-insensitively.
_DESCRIPTOR_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")

ALLOWED_DIVERSITY_FILTERS = {
    "IdenticalMurckoScaffold", "IdenticalTopologicalScaffold",
    "ScaffoldSimilarity", "PenalizeSameSmiles", "BitBirchDiversityFilter",
}

PENALTY_FUNCTIONS = {"Step", "Linear", "Tanh", "Sigmoid", "Erf"}
INTRINSIC_REWARDS = {"RND", "Information"}

# Both termination criteria the website's stage editor offers.
ALLOWED_TERMINATIONS = {"simple", "plateau"}


def _num(value, field):
    """Coerce a user value to a finite float, rejecting non-numeric input (e.g. an injected
    TOML fragment), bools, and inf/nan so it can never reach the config as raw text."""
    if isinstance(value, bool):
        raise TamarindInputError(f"REINVENT: '{field}' must be numeric (got {value!r}).")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise TamarindInputError(f"REINVENT: '{field}' must be numeric (got {value!r}).")
    if not math.isfinite(result):
        raise TamarindInputError(f"REINVENT: '{field}' must be finite (got {value!r}).")
    return result


def _int(value, field):
    if isinstance(value, bool):
        raise TamarindInputError(f"REINVENT: '{field}' must be an integer (got {value!r}).")
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: an infinite float (e.g. JSON 1e309) reaching int().
        raise TamarindInputError(
            f"REINVENT: '{field}' must be a finite integer (got {value!r})."
        )


def _bool(value, field):
    """Coerce a user value to a real bool, accepting only unambiguous truthy/falsey tokens.
    Prevents a string like 'false\\n[injected]' from being emitted as raw TOML."""
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in ("true", "1", "yes"):
        return True
    if token in ("false", "0", "no", ""):
        return False
    raise TamarindInputError(f"REINVENT: '{field}' must be true or false (got {value!r}).")


def _toml_dumps(node):
    """Serialize a dict to TOML via a real writer, so every string is escaped and no value
    can introduce a new key or table. Imported lazily so a missing dependency only affects
    TOML generation, never unrelated get_inputs code paths that import this module."""
    import tomli_w
    return tomli_w.dumps(node)


def _toml_kv(key, value):
    """One escaped `key = value` TOML line (path/string values that would otherwise be
    interpolated raw)."""
    return _toml_dumps({key: value})


def _dumps_component(prefix, element):
    """Serialize one scoring-component element under `prefix` (an array-of-tables path
    like 'stage.scoring.component')."""
    node = [element]
    for key in reversed(prefix.split(".")):
        node = {key: node}
    return "\n" + _toml_dumps(node)


def _responder_toml(responder_endpoint):
    """The native [responder] section: REINVENT POSTs a JSON record to the endpoint per RL step / TL epoch."""
    if not responder_endpoint:
        return ""
    return "\n" + _toml_dumps({"responder": {"endpoint": str(responder_endpoint), "frequency": 1}})


def generate_staged_learning_toml(config_dict, output_path=None, agent_file_override=None,
                                  responder_endpoint=None):
    """Generate stage1.toml for RL staged learning with multi-stage support."""
    if output_path is None:
        output_path = os.path.join(_work_dir(), "config", "stage1.toml")

    model_type = config_dict.get("modelType", "reinvent")
    prior_file = resolve_prior(model_type, config_dict.get("priorVariant"))

    agent = agent_file_override if agent_file_override else prior_file

    rate = _num(config_dict.get("rate", 0.0001), "rate")
    batch_size = _int(config_dict.get("batch_size", 100), "batch_size")
    sigma = _int(config_dict.get("sigma", 128), "sigma")

    toml = f'''run_type = "staged_learning"
device = "{DEVICE}"
tb_logdir = "tb_stage1"
json_out_config = "_stage1.json"

[parameters]
prior_file = "{prior_file}"
agent_file = "{agent}"
summary_csv_prefix = "stage1"
batch_size = {batch_size}
use_checkpoint = false
'''

    # Non-Reinvent models need a smiles_file in parameters
    if model_type in SMILES_REQUIRED_MODELS:
        smiles_file = config_dict.get("rlSmilesFile", "")
        if smiles_file:
            # Callers pre-stage this to a fixed local path; escape it anyway so a future
            # caller can't inject into stage1.toml (which executes scoring components).
            toml += _toml_kv("smiles_file", str(smiles_file))

    toml += f'''
[learning_strategy]
type = "dap"
sigma = {sigma}
rate = {rate}
'''

    # Diversity filter (top-level, before stages)
    diversity_filter = config_dict.get("diversityFilter")
    if isinstance(diversity_filter, str):
        diversity_filter = json.loads(diversity_filter)
    intrinsic_reward = None
    if diversity_filter and diversity_filter.get("enabled"):
        toml += _diversity_filter_toml(diversity_filter)
        intrinsic_reward = diversity_filter.get("intrinsic_reward") or None

    # Inception (top-level, before stages)
    inception = config_dict.get("inception")
    if isinstance(inception, str):
        inception = json.loads(inception)
    if inception and inception.get("enabled"):
        toml += _inception_toml(inception)

    # Build stages
    stages = config_dict.get("stages")
    if isinstance(stages, str):
        stages = json.loads(stages)

    # Backward compatibility: wrap flat scoringComponents in a single stage
    if not stages:
        scoring_components = config_dict.get("scoringComponents")
        if isinstance(scoring_components, str):
            scoring_components = json.loads(scoring_components)
        if not scoring_components:
            smarts = config_dict.get("smarts", DEFAULT_SMARTS)
            scoring_components = [
                {"type": "custom_alerts", "enabled": True, "smarts": smarts},
                {"type": "QED", "enabled": True, "weight": _num(config_dict.get("qed_weight", 0.6), "qed_weight")},
                {"type": "NumAtomStereoCenters", "enabled": True,
                 "weight": _num(config_dict.get("stereo_weight", 0.4), "stereo_weight"),
                 "transform": "left_step", "low": 0},
            ]
        # Route through _int/_num so an infinite/overflowing value (e.g. JSON 1e309) raises a
        # clean input error here instead of an uncaught OverflowError while building the stage.
        stages = [{
            "max_steps": _int(config_dict.get("max_steps", 300), "max_steps"),
            "max_score": 1.0,
            "min_steps": 0,
            "termination": "simple",
            "scoringComponents": scoring_components,
        }]

    last_chkpt = None
    for i, stage in enumerate(stages):
        stage_num = i + 1
        max_steps = _int(stage.get("max_steps", 300), "max_steps")
        max_score = _num(stage.get("max_score", 1.0), "max_score")
        min_steps = _int(stage.get("min_steps", 0), "min_steps")
        if min_steps >= max_steps:
            # REINVENT 4.9 rejects this at config read; say which stage and why.
            raise TamarindInputError(
                f"Stage {stage_num}: Min Steps ({min_steps}) must be less than Max Steps ({max_steps}).")
        termination = stage.get("termination", "simple")
        if termination not in ALLOWED_TERMINATIONS:
            raise TamarindInputError(f"Unsupported stage termination '{termination}'.")
        if intrinsic_reward:
            # An intrinsic reward lifts scores past 1.0, so a score-based stop would end the
            # stage on its first steps; run each stage to max_steps instead.
            termination = "null"
        chkpt_file = f"stage{stage_num}.chkpt"
        last_chkpt = chkpt_file

        toml += f'''
[[stage]]
max_score = {max_score}
max_steps = {max_steps}
min_steps = {min_steps}
termination = "{termination}"
chkpt_file = "{chkpt_file}"

[stage.scoring]
type = "geometric_mean"
'''
        stage_components = stage.get("scoringComponents", [])
        if isinstance(stage_components, str):
            stage_components = json.loads(stage_components)
        for comp in stage_components:
            if not comp.get("enabled", True):
                continue
            toml += _generate_component_toml(comp, prefix="stage.scoring.component")

    toml += _responder_toml(responder_endpoint)

    with open(output_path, 'w') as f:
        f.write(toml)

    # Return last checkpoint name for TL stage
    return last_chkpt


def _choice(value, allowed, field):
    if value not in allowed:
        raise TamarindInputError(f"REINVENT: unsupported {field} {value!r}.")
    return value


def _unit(value, field):
    result = _num(value, field)
    if not 0.0 <= result <= 1.0:
        raise TamarindInputError(f"REINVENT: '{field}' must be between 0 and 1 (got {value!r}).")
    return result


def _diversity_filter_toml(df):
    """[diversity_filter] table. Each type only gets the parameters it reads."""
    df_type = df.get("type", "IdenticalMurckoScaffold")
    if df_type not in ALLOWED_DIVERSITY_FILTERS:
        raise TamarindInputError(f"Unsupported diversity filter type '{df_type}'.")
    table = {"type": df_type}
    if df_type != "PenalizeSameSmiles":
        table["bucket_size"] = _int(df.get("bucket_size", 25), "bucket_size")
        table["minscore"] = _unit(df.get("minscore", 0.4), "minscore")
    if df_type == "ScaffoldSimilarity":
        table["minsimilarity"] = _unit(df.get("minsimilarity", 0.4), "minsimilarity")
    if df_type == "PenalizeSameSmiles" and df.get("penalty_multiplier") is not None:
        table["penalty_multiplier"] = _unit(df["penalty_multiplier"], "penalty_multiplier")
    if df_type == "BitBirchDiversityFilter":
        table["merge_threshold"] = _unit(df.get("merge_threshold", 0.65), "merge_threshold")
    if df.get("penalty_function"):
        table["penalty_function"] = _choice(df["penalty_function"], PENALTY_FUNCTIONS, "penalty function")
    if df.get("intrinsic_reward"):
        table["intrinsic_reward"] = _choice(df["intrinsic_reward"], INTRINSIC_REWARDS, "intrinsic reward")
    return "\n" + _toml_dumps({"diversity_filter": table})


def _inception_toml(inception):
    memory_size = _int(inception.get("memory_size", 50), "memory_size")
    sample_size = _int(inception.get("sample_size", 10), "sample_size")
    if sample_size > memory_size:
        raise TamarindInputError(
            f"Inception sample size ({sample_size}) can't exceed the memory size ({memory_size}).")
    table = {"memory_size": memory_size, "sample_size": sample_size}
    if inception.get("smiles_file"):
        table["smiles_file"] = str(inception["smiles_file"])
    for key in ("is_weighted_sampling", "is_weighted_scores"):
        if inception.get(key) is not None:
            table[key] = _bool(inception[key], key)
    if inception.get("diversity_penalty_weight") is not None:
        table["diversity_penalty_weight"] = _unit(inception["diversity_penalty_weight"],
                                                  "diversity_penalty_weight")
    return "\n" + _toml_dumps({"inception": table})


# Keep old name as alias for backward compatibility
def generate_stage1_toml(config_dict, output_path=None):
    return generate_staged_learning_toml(config_dict, output_path)


def _build_transform(comp):
    """Build a typed, allowlisted transform sub-table, or None when absent. Unknown
    transforms fail closed instead of being silently dropped."""
    transform = comp.get("transform")
    if not transform or transform == "none":
        # Absent or explicitly "none" -> no transform table.
        return None
    if transform not in ALLOWED_TRANSFORMS:
        raise TamarindInputError(
            f"REINVENT scoring: unsupported transform '{transform}'."
        )
    if transform == "sigmoid":
        return {"type": "sigmoid", "high": _num(comp.get("high", 500.0), "high"),
                "low": _num(comp.get("low", 200.0), "low"), "k": _num(comp.get("k", 0.25), "k")}
    if transform == "double_sigmoid":
        return {"type": "double_sigmoid", "high": _num(comp.get("high", 500.0), "high"),
                "low": _num(comp.get("low", 200.0), "low"),
                "coef_div": 500.0, "coef_si": 20.0, "coef_se": 20.0}
    if transform == "left_step":
        return {"type": "left_step", "low": _num(comp.get("low", 0), "low")}
    if transform == "right_step":
        return {"type": "right_step", "high": _num(comp.get("high", 1.0), "high")}
    if transform == "step":
        return {"type": "step", "low": _num(comp.get("low", 0), "low"),
                "high": _num(comp.get("high", 1.0), "high")}
    if transform == "reverse_sigmoid":
        return {"type": "reverse_sigmoid", "high": _num(comp.get("high", 10.0), "high"),
                "low": _num(comp.get("low", 1.0), "low"), "k": _num(comp.get("k", 0.4), "k")}
    if transform == "symmetric_exponential_decay":
        if comp.get("target") in (None, ""):
            raise TamarindInputError("The 'Target value' transform needs a target.")
        k = _num(comp.get("k", 1.0), "k")
        if k <= 0:
            raise TamarindInputError(f"REINVENT: 'k' must be positive (got {k!r}).")
        return {"type": "symmetric_exponential_decay", "target": _num(comp["target"], "target"), "k": k}
    # exponential_decay
    return {"type": "exponential_decay", "k": _num(comp.get("k", 0.1), "k")}


def _reference_smiles(comp):
    # smiles arrives as a bare string (UI) or a list (API caller); normalize to a list of
    # non-empty strings so the TOML array holds real SMILES, not a stringified list literal.
    # A UI string may hold several references separated by commas/whitespace, neither of which
    # can appear inside a SMILES.
    smiles = comp.get("smiles", "")
    smiles_list = smiles if isinstance(smiles, list) else re.split(r"[\s,]+", str(smiles))
    smiles_list = [str(s).strip() for s in smiles_list if str(s).strip()]
    if not smiles_list:
        raise TamarindInputError(
            f"The {comp.get('type')} scoring component requires a reference SMILES.")
    return smiles_list


def _with_filter(comp, element, endpoint):
    """Mark a component as a hard filter: molecules outside the step window score 0 overall
    instead of contributing a low reward. REINVENT requires a step transform for this."""
    if not _bool(comp.get("filter", False), "filter"):
        return element
    transform = (endpoint.get("transform") or {}).get("type")
    if transform not in FILTER_TRANSFORMS:
        raise TamarindInputError(
            f"{comp.get('type')}: a hard filter needs a step, left_step or right_step transform.")
    element[comp["type"]]["filter"] = True
    return element


def _generate_component_toml(comp, prefix="stage.scoring.component"):
    """Generate TOML for a single scoring component.

    The component `type` is allowlisted (and command-executing types like ExternalProcess
    are hard-blocked), every field is typed, and the result is serialized with a real TOML
    writer -- so tenant-supplied values are escaped and can never inject a new key, table,
    or scoring component into the worker's config.
    """
    comp_type = comp.get("type")
    if comp_type in PROHIBITED_COMPONENT_TYPES:
        raise TamarindInputError(
            f"REINVENT scoring component '{comp_type}' is not permitted."
        )
    if comp_type not in ALLOWED_COMPONENT_TYPES:
        raise TamarindInputError(
            f"REINVENT scoring: unknown scoring component type {comp_type!r}."
        )

    if comp_type == "custom_alerts":
        smarts_raw = comp.get("smarts", DEFAULT_SMARTS)
        smarts_list = re.findall(r'"([^"]*)"', smarts_raw)
        if not smarts_list:
            smarts_list = [s.strip() for s in smarts_raw.split('\n') if s.strip()]
        element = {"custom_alerts": {"endpoint": [
            {"name": "Alerts", "params": {"smarts": smarts_list}}]}}
        return _dumps_component(prefix, element)

    if comp_type in ("TanimotoSimilarity", "PathFPSimilarity"):
        if comp_type == "TanimotoSimilarity":
            name = "Tanimoto similarity"
            params = {"smiles": _reference_smiles(comp),
                      "radius": _int(comp.get("radius", 3), "radius"),
                      "use_counts": True, "use_features": True}
        else:
            name = "Path fingerprint similarity"
            params = {"smiles": _reference_smiles(comp),
                      "min_path": _int(comp.get("min_path", 1), "min_path"),
                      "max_path": _int(comp.get("max_path", 7), "max_path"),
                      "n_bits": _int(comp.get("n_bits", 2048), "n_bits")}
        if comp.get("aggregation"):
            params["aggregation"] = _choice(comp["aggregation"], SIMILARITY_AGGREGATIONS, "aggregation")
        element = {comp_type: {"endpoint": [{
            "name": name, "weight": _num(comp.get("weight", 0.5), "weight"), "params": params,
        }]}}
        return _dumps_component(prefix, element)

    if comp_type in ("GroupCount", "MatchingSubstructure"):
        smarts_raw = comp.get("smarts", "")
        smarts_list = re.findall(r'"([^"]*)"', smarts_raw)
        if not smarts_list and smarts_raw.strip():
            smarts_list = [smarts_raw.strip()]
        smarts_val = smarts_list[0] if smarts_list else ""
        endpoint = {
            "name": comp_type,
            "weight": _num(comp.get("weight", 0.5), "weight"),
            "params": {"smarts": smarts_val},
        }
        if comp_type == "MatchingSubstructure":
            # _bool, not bool(): bool("false") is True, silently flipping the flag.
            endpoint["params"]["use_chirality"] = _bool(comp.get("use_chirality", False), "use_chirality")
        return _dumps_component(prefix, {comp_type: {"endpoint": [endpoint]}})

    # Generic component (QED, MolecularWeight, SlogP, TPSA, etc.) and RDKitDescriptors,
    # which is the same shape plus the descriptor it computes.
    endpoint = {"name": comp_type, "weight": _num(comp.get("weight", 0.5), "weight")}
    if comp_type == "RDKitDescriptors":
        descriptor = str(comp.get("descriptor") or "").strip()
        if not _DESCRIPTOR_NAME.match(descriptor):
            raise TamarindInputError(
                f"RDKitDescriptors needs an RDKit descriptor name (got {descriptor!r}).")
        endpoint["name"] = descriptor
        endpoint["params"] = {"descriptor": descriptor}
    transform = _build_transform(comp)
    if transform is not None:
        endpoint["transform"] = transform
    element = _with_filter(comp, {comp_type: {"endpoint": [endpoint]}}, endpoint)
    return _dumps_component(prefix, element)


def generate_tl_toml(config_dict, output_path=None, last_chkpt=None, responder_endpoint=None):
    """Generate transfer_learning.toml. Also splits input CSV into train/validation.

    Fixes:
      - Prevents empty train file when dataset is tiny (e.g., 1 row).
      - Cleans/filters blank SMILES.
      - Uses a safe split policy:
          * 1 row  -> train=1, val=1 (duplicate)
          * 2 rows -> train=1, val=1
          * >=3    -> 80/20 split with at least 1 in each
    """
    if output_path is None:
        output_path = os.path.join(_work_dir(), "config", "transfer_learning.toml")

    # Write smi files to the same directory as the TOML
    out_dir = os.path.dirname(output_path)

    smiles_col = config_dict.get("smilesCol", "SMILES")
    num_epochs = int(config_dict.get("num_epochs", 50))
    batch_size = int(config_dict.get("batch_size", 100))
    # Coerce to real bools then emit the TOML literal, so a crafted string can't inject a table.
    standardize = str(_bool(config_dict.get("standardize_smiles", True), "standardize_smiles")).lower()
    randomize = str(_bool(config_dict.get("randomize_smiles", True), "randomize_smiles")).lower()
    internal_diversity = str(_bool(config_dict.get("internal_diversity") or False, "internal_diversity")).lower()

    # Determine the input model file from the last RL stage checkpoint
    if last_chkpt is None:
        stages = config_dict.get("stages")
        if isinstance(stages, str):
            stages = json.loads(stages)
        if stages and len(stages) > 0:
            last_chkpt = f"stage{len(stages)}.chkpt"
        else:
            last_chkpt = "stage1.chkpt"

    # Read input CSV (produced upstream) and extract SMILES
    input_path = os.path.join(_work_dir(), "input", "input.csv")
    with open(input_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or smiles_col not in reader.fieldnames:
            raise TamarindInputError(
                f"SMILES column '{smiles_col}' not found in CSV header. "
                f"Available columns: {reader.fieldnames}"
            )
        rows = [(row.get(smiles_col) or "").strip() for row in reader]

    # Drop empty lines
    rows = [smi for smi in rows if smi]
    if not rows:
        raise TamarindInputError(f"No SMILES found in column '{smiles_col}' of {input_path}")

    # Filter out SMILES with tokens unsupported by mol2mol model
    model_type = config_dict.get("modelType", "reinvent")
    if model_type == "mol2mol":
        unsupported = ["[S+]", "[B-]", "[BH-]", "[se]", "[te]"]
        rows = [smi for smi in rows if not any(tok in smi for tok in unsupported)]
        if not rows:
            raise TamarindInputError("All SMILES were filtered out as unsupported for mol2mol")

    random.shuffle(rows)
    n = len(rows)

    # Safe split
    if n == 1:
        train_rows = rows
        val_rows = rows  # duplicate so validation isn't empty
    elif n == 2:
        train_rows = [rows[0]]
        val_rows = [rows[1]]
    else:
        n_train = int(0.8 * n)
        # ensure both sets have at least 1
        n_train = max(1, min(n_train, n - 1))
        train_rows = rows[:n_train]
        val_rows = rows[n_train:]

    train_file = "input_train.smi"
    val_file = "input_validation.smi"
    with open(os.path.join(out_dir, train_file), "w") as f:
        f.writelines(smi + "\n" for smi in train_rows)
    with open(os.path.join(out_dir, val_file), "w") as f:
        f.writelines(smi + "\n" for smi in val_rows)

    toml = f'''run_type = "transfer_learning"
device = "{DEVICE}"
tb_logdir = "tb_TL"

[parameters]
num_epochs = {num_epochs}
save_every_n_epochs = {TL_SAVE_EVERY_N_EPOCHS}
batch_size = {batch_size}
sample_batch_size = 2000
input_model_file = "{last_chkpt}"
output_model_file = "TL_reinvent.model"
smiles_file = "{train_file}"
validation_smiles_file = "{val_file}"
standardize_smiles = {standardize}
randomize_smiles = {randomize}
randomize_all_smiles = false
internal_diversity = {internal_diversity}
'''
    toml += _responder_toml(responder_endpoint)
    with open(output_path, "w") as f:
        f.write(toml)


# LinkInvent's prior reads an attachment point as a bare "*". REINVENT's own sampler turns a numbered "[*:1]" into
# "[*]", a token the prior's vocabulary lacks, so a numbered or bracketed warhead file stops in Vocabulary.encode with
# a KeyError. The numbers are dropped by the sampler anyway, so write the bare "*" it needs.
_LINKINVENT_BRACKETED_ATTACHMENT = re.compile(r"\[\*(?::\d+)?\]")


def normalize_linkinvent_warheads(text):
    """Warhead-pair text with every "[*]" or "[*:N]" attachment point written as "*"; comment lines are kept."""
    return "".join(
        line if line.lstrip().startswith("#") else _LINKINVENT_BRACKETED_ATTACHMENT.sub("*", line)
        for line in text.splitlines(keepends=True))


def normalize_linkinvent_warhead_file(path):
    """Rewrite a downloaded LinkInvent warhead file in place, only when it holds such an attachment point."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8", errors="surrogateescape", newline="") as fh:
        text = fh.read()
    fixed = normalize_linkinvent_warheads(text)
    if fixed != text:
        with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
            fh.write(fixed)


# ---------------------------------------------------------------------------------------------------------------
# Inference side. Vendored from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8, get_inputs.py
# Inputs._write_sampling_toml (lines 27653-27694). Same validation and same TOML; strings go through the TOML
# writer (the original interpolated them raw, they were internal paths there) and the model path is a plain file.

# REINVENT4 sampling strategies; anything else is rejected (the value is written into the sampling TOML).
ALLOWED_SAMPLE_STRATEGIES = {"multinomial", "beamsearch"}


def write_sampling_toml(output_path, model_file, num_smiles, smiles_file=None, sample_strategy=None,
                        temperature=None):
    """Write the sampling TOML the built-in reinvent-inference tool wrote (device from REINVENT_DEVICE)."""
    # Coerce user-controlled values (numDesigns/temp/sampleStrat) to safe typed literals.
    try:
        num_smiles = int(num_smiles)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: an infinite float (e.g. JSON 1e309) reaching int().
        raise TamarindInputError(f"numDesigns must be a finite integer (got {num_smiles!r}).")
    if temperature is not None:
        if isinstance(temperature, bool):
            raise TamarindInputError(f"temp must be numeric (got {temperature!r}).")
        try:
            temperature = float(temperature)
        except (TypeError, ValueError):
            raise TamarindInputError(f"temp must be numeric (got {temperature!r}).")
        if not math.isfinite(temperature):
            raise TamarindInputError(f"temp must be a finite number (got {temperature!r}).")
    if sample_strategy is not None and sample_strategy not in ALLOWED_SAMPLE_STRATEGIES:
        raise TamarindInputError(f"Unsupported sample strategy '{sample_strategy}'.")
    parameters = {
        "model_file": str(model_file),
        "output_file": "sampling.csv",
        "num_smiles": num_smiles,
        "unique_molecules": True,
        "randomize_smiles": True,
    }
    if smiles_file:
        parameters["smiles_file"] = str(smiles_file)
    if sample_strategy:
        parameters["sample_strategy"] = sample_strategy
    if temperature is not None:
        parameters["temperature"] = temperature
    toml = _toml_dumps({"run_type": "sampling", "device": DEVICE, "parameters": parameters})
    with open(output_path, "w") as f:
        f.write(toml)
