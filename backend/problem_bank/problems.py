from problem_bank.numpy_problems import NUMPY_PROBLEMS
from problem_bank.pytorch_problems import PYTORCH_PROBLEMS
from problem_bank.nn_problems import NN_PROBLEMS
from problem_bank.attention_problems import ATTENTION_PROBLEMS
from problem_bank.loss_problems import LOSS_PROBLEMS
from problem_bank.transformer_problems import TRANSFORMER_PROBLEMS
from problem_bank.misc_problems import MISC_PROBLEMS
from problem_bank.llm_problems import LLM_PROBLEMS
from problem_bank.moe_problems import MOE_PROBLEMS
from problem_bank.generation_training_problems import GENERATION_TRAINING_PROBLEMS
from problem_bank.multimodal_problems import MULTIMODAL_PROBLEMS
from problem_bank.llm_training_problems import LLM_TRAINING_PROBLEMS
from problem_bank.rlhf_problems import RLHF_PROBLEMS
from problem_bank.rag_quant_problems import RAG_QUANT_PROBLEMS
from problem_bank.rlhf_advanced_problems import RLHF_ADVANCED_PROBLEMS
from problem_bank.expansion_problems import EXPANSION_PROBLEMS

PROBLEMS = (
    NUMPY_PROBLEMS
    + PYTORCH_PROBLEMS
    + NN_PROBLEMS
    + ATTENTION_PROBLEMS
    + LOSS_PROBLEMS
    + TRANSFORMER_PROBLEMS
    + MISC_PROBLEMS
    + LLM_PROBLEMS
    + MOE_PROBLEMS
    + GENERATION_TRAINING_PROBLEMS
    + MULTIMODAL_PROBLEMS
    + LLM_TRAINING_PROBLEMS
    + RLHF_PROBLEMS
    + RAG_QUANT_PROBLEMS
    + RLHF_ADVANCED_PROBLEMS
    + EXPANSION_PROBLEMS
)
