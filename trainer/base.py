from utils.logger import Logger
from utils.criterion import get_criterion
from utils.optimizer import get_optimizer

import tqdm
import torch


class BaseTrainer:
    def __init__(
        self, 
        models, 
        train_loader, 
        val_loader, 
        test_loader,  
        **kwargs
    ):
        self.models = models
        self.num_models = len(models)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.model_config = kwargs
        
        self.device = kwargs.get("device", "cpu")
        for model in self.models:
            model.to(self.device)  # load weights to specific device
        
        self.beta1 = self.model_config.get("beta1", 0.9)
        self.beta2 = self.model_config.get("beta2", 0.999)
        self.weight_decay = kwargs.get("weight_decay", 0.0)
        self.learning_rate = kwargs.get("learning_rate", 0.001)
        self.batch_size = kwargs.get("batch_size", 128)
        
        # get optimizer
        if isinstance(kwargs.get("optimizer"), list):
            optimizer_str_list = kwargs.get("optimizer", ['adam'] * self.num_models)
            assert len(optimizer_str_list) == self.num_models, "The number of optimizers must be equal to the number of the models to be trained"
            
            self.optimizers = []
            for i, optimizer_name in enumerate(optimizer_str_list):
                self.optimizers.append(get_optimizer(optimizer_name, self.models[i].parameters(), self.learning_rate, weight_decay=self.weight_decay, betas=(self.beta1, self.beta2)))

        else:
            if self.num_models > 1:
                self.optimizers = []
                for i in range(self.num_models):
                    self.optimizers.append(get_optimizer(kwargs.get("optimizer", 'adam'), self.models[i].parameters(), self.learning_rate, weight_decay=self.weight_decay, betas=(self.beta1, self.beta2)))
            else:
                # only one model to be trained
                self.optimizer = get_optimizer(kwargs.get("optimizer", 'adam'), self.models[0].parameters(), self.learning_rate, weight_decay=self.weight_decay, betas=(self.beta1, self.beta2))
            
        self.criterion = get_criterion(kwargs.get("criterion", 'bce'))
        self.num_epochs = kwargs.get("num_epochs", 10)
        self.eval_interval = kwargs.get("eval_interval", 1)
        self.early_stopping_patience = kwargs.get("early_stopping_patience", 5)
        self.max_grad_norm = kwargs.get("max_grad_norm", None)

    def fit(self):
        self.models[0].train()
        total_loss = 0

        self.log(f"Starting training ...", mode='train')
        min_val_loss = float('inf')
        epochs_no_improve = 0
        for epoch in range(self.models[0].current_epoch, self.num_epochs):
            epoch_loss = 0
            for batch in tqdm.tqdm(self.train_loader, desc="Training"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                y_pred = self.model((data, labels))
                loss = self.criterion(y_pred, labels)
                loss.backward()
                # gradient clipping
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.models[0].parameters(), max_norm=self.max_grad_norm)
                    
                self.optimizer.step()

                epoch_loss += loss.item()

            self.log(f"Epoch {epoch + 1}/{self.num_epochs} - Loss: {epoch_loss / len(self.train_loader)}", mode='train')
            total_loss += epoch_loss
            self.models[0].current_epoch = epoch + 1
            
            if (epoch + 1) % self.eval_interval == 0:
                val_loss = self.evaluate()
                self.log(f"Epoch {epoch + 1}/{self.num_epochs} - Validation Loss: {val_loss}", mode='eval')

                if val_loss < min_val_loss:
                    min_val_loss = val_loss
                    epochs_no_improve = 0
                    self.models[0].save()
                else:
                    epochs_no_improve += 1

                if epochs_no_improve >= self.early_stopping_patience:
                    self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                    break

        return total_loss / self.num_epochs

    def evaluate(self):
        self.models[0].eval()
        total_loss = 0

        with torch.no_grad():
            self.log(f"Starting evaluation ...", mode='eval')
            for batch in tqdm.tqdm(self.val_loader, desc="Evaluating"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                output = self.model((data, labels))
                loss = self.criterion(output, labels)

                total_loss += loss.item()

        return total_loss / len(self.val_loader)

    def test(self):
        self.models[0].eval()
        total_loss = 0

        with torch.no_grad():
            self.log(f"Starting testing ...", mode='test')
            for batch in tqdm.tqdm(self.test_loader, desc="Testing"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                output = self.model((data, labels))
                loss = self.criterion(output, labels)

                total_loss += loss.item()

        return total_loss / len(self.test_loader)
    
    def overall_gradient_norm(self, log=False):
        total_norm = 0
        for p in self.models[0].parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
                
        total_norm = total_norm ** 0.5
        if log:
            self.log(
                message=f"epoch {self.models[0].current_epoch} - Gradient norm: {total_norm:.4f}",
                log_file_name="gradient-norm", save_to_file=True
            )
        
        return total_norm
    
    def log(self, message, mode='train', save_to_file=False, log_file_name=None):
        content = f"Model {self.models[0].model_name} [{mode}] : {message}"
        Logger().log(content)
        if save_to_file:
            Logger().save(message=content, log_file_name=log_file_name)
            
    