import torch
import sulp

def test(dataloader, model, loss_fn, device, preds=True):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss = 0
    all_pred = torch.tensor((), device=device)
    all_y = torch.tensor((), device=device)
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            test_loss += loss_fn(logits, y).item()

            if preds:
                pred = torch.sigmoid(logits)
                all_pred = torch.cat((all_pred, pred), 0) 
                all_y = torch.cat((all_y, y), 0) 
    test_loss /= num_batches
    return all_y.cpu().numpy(), all_pred.cpu().numpy(), test_loss

def train(dataloader, model, loss_fn, optimizer, device, epochs=10, val_dataloader=None, verbose=True):
    num_batches = len(dataloader)
    model.train()
    history = {"train_loss": [],
               "val_loss": []}

    for i in range(epochs):
        train_loss = 0
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)

            pred = model(X)
            loss = loss_fn(pred, y)
            train_loss += loss.item()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        epoch_loss = train_loss / num_batches
        if verbose:
            print(f"epoch: {i + 1}/{epochs} loss: {epoch_loss:.3f}")

        val_loss = 0
        if val_dataloader is not None:
            _, _, val_loss = test(val_dataloader, model, loss_fn, device, preds=False)
            model.train()

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
    return history

VAL_STEP = 20
def train_uldp(dataloader, model, loss_fn, optimizer, z, C, qN, device, steps=10,
        val_dataloader=None, verbose=True):
    model.train()   # modes for layers
    history = {"train_loss": [],
               "val_loss": []}

    ga = sulp.GradAccumulator(model.named_parameters(), C, qN)
    params, buffers = sulp.detach_params(model)  # copies without autograd
    gf = sulp.make_gradient_func(model, loss_fn)

    for i in range(steps):
        for batch, (X, g_id, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)
            g_id = g_id.to(device)

            sample_grads = gf(params, buffers, X, y)
            ga.accumulate(sample_grads, g_id)

        num_samples = ga.apply()   # copies grad to model
        # model.parameters() would work here too, but checking
        # for requires_grad would be needed so that frozen
        # parameters do not get perturbed
        sulp.add_noise(ga.params, z, C, qN)

        # Param update
        optimizer.step()
        optimizer.zero_grad()

        val_loss = 0
        if (i + 1) % VAL_STEP == 0:
            if val_dataloader is not None:
                _, _, val_loss = test(val_dataloader, model, loss_fn, device, preds=False)
                model.train()
            if verbose:
                print(f"step: {i + 1}/{steps} val_loss: {val_loss:.3f}")

        history["train_loss"].append(0)
        history["val_loss"].append(val_loss)
    history["norms"] = ga.norm_stats
    return history

