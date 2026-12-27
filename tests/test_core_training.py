from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")


def test_tiny_training_checkpoint_reload_and_resume(tmp_path):
    from wserf_core.generate import load_model
    from wserf_core.prepare_data import write_token_file
    from wserf_core.tokenizer import ByteTokenizer
    from wserf_core.train import train

    data_dir = tmp_path / "processed"
    output_dir = tmp_path / "checkpoints"
    tokenizer = ByteTokenizer()
    sample = tokenizer.encode("Привет, Wserf Core! Hello world. " * 30)
    write_token_file(data_dir / "train.bin", sample)
    write_token_file(data_dir / "validation.bin", sample)
    write_token_file(data_dir / "test.bin", sample)
    tokenizer.save(data_dir / "tokenizer.json")

    args = Namespace(
        steps=2,
        eval_interval=1,
        eval_batches=1,
        batch_size=2,
        grad_accumulation=1,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=16,
        learning_rate=1e-3,
        weight_decay=0.01,
        grad_clip=1.0,
        seed=7,
        device="cpu",
        no_amp=True,
        resume=None,
        data_dir=str(data_dir),
        out_dir=str(output_dir),
    )
    result = train(args)
    assert result["completed_steps"] == 2
    assert (output_dir / "best.pt").is_file()
    assert (output_dir / "last.pt").is_file()
    assert (output_dir / "tokenizer.json").is_file()
    last_checkpoint = torch.load(
        output_dir / "last.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert last_checkpoint["best_validation_loss"] == pytest.approx(
        result["best_validation_loss"]
    )
    assert "torch_rng_state" in last_checkpoint

    from wserf_core.evaluate import evaluate_checkpoint

    evaluation = evaluate_checkpoint(
        output_dir / "best.pt",
        data_dir=data_dir,
        batch_size=2,
        eval_batches=2,
        device="cpu",
    )
    assert evaluation["test_loss"] > 0
    assert (output_dir / "evaluation.json").is_file()

    model, loaded_tokenizer, device = load_model(output_dir / "best.pt", "cpu")
    prompt = torch.tensor([loaded_tokenizer.encode("Привет", add_eos=False)], device=device)
    generated = model.generate(prompt, max_new_tokens=2)
    assert generated.shape[1] == prompt.shape[1] + 2

    args.steps = 3
    args.resume = str(output_dir / "last.pt")
    resumed = train(args)
    assert resumed["completed_steps"] == 3
