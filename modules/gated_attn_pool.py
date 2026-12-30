import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py

class GatedMILClassifier(nn.Module):
    def __init__(self, d_model=1024, num_classes=2, latent_dim=128, dropout=0.0,
                 attention_dropout=0.0, use_layer_norm=False, use_batch_norm=False,
                 use_skip_connection=False, post_softmax_dropout=False):
        super(GatedMILClassifier, self).__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.use_layer_norm = use_layer_norm
        self.use_batch_norm = use_batch_norm
        self.use_skip_connection = use_skip_connection
        self.post_softmax_dropout = post_softmax_dropout
        
        self.V = nn.Linear(d_model, latent_dim)
        self.U = nn.Linear(d_model, latent_dim)
        self.w = nn.Linear(latent_dim, 1)
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.attention_dropout = nn.Dropout(attention_dropout) if attention_dropout > 0 else nn.Identity()
        
        if use_layer_norm:
            self.layer_norm_attn = nn.LayerNorm(latent_dim)
            self.layer_norm_pooled = nn.LayerNorm(d_model)
        
        if use_batch_norm:
            self.batch_norm_attn = nn.BatchNorm1d(latent_dim)
            self.batch_norm_pooled = nn.BatchNorm1d(d_model)
        
        if use_skip_connection and latent_dim != d_model:
            self.skip_proj = nn.Linear(d_model, latent_dim)
        
        if dropout > 0.3:
            self.classifier = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(d_model // 2, num_classes)
            )
        else:
            self.classifier = nn.Linear(d_model, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights with proper scaling for better training stability."""
        nn.init.xavier_uniform_(self.V.weight)
        nn.init.xavier_uniform_(self.U.weight)
        nn.init.xavier_uniform_(self.w.weight)
        
        if self.V.bias is not None:
            nn.init.zeros_(self.V.bias)
        if self.U.bias is not None:
            nn.init.zeros_(self.U.bias)
        if self.w.bias is not None:
            nn.init.zeros_(self.w.bias)
        
        if isinstance(self.classifier, nn.Linear):
            nn.init.xavier_uniform_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)
        else:
            for module in self.classifier:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)

    def compute_attention(self, F_features, attention_mask=None):
        """
        Compute gated attention with regularization.
        Input: [batch_size, num_F, d_model]
        Output: [batch_size, num_F]

        Args:
            F_features: Input features [batch_size, num_F, d_model]
            attention_mask: Optional boolean mask [batch_size, num_F] where True = valid, False = padding.
                When provided, padded positions are set to -inf before softmax so they receive zero attention.
        """
        F_features_dropped = self.dropout(F_features)

        K = torch.tanh(self.V(F_features_dropped))
        Q = torch.sigmoid(self.U(F_features_dropped))

        if self.use_skip_connection:
            if hasattr(self, 'skip_proj'):
                residual = self.skip_proj(F_features_dropped)
            else:
                residual = F_features_dropped
            K = K + residual

        if self.use_layer_norm:
            K = self.layer_norm_attn(K)
        elif self.use_batch_norm:
            batch_size = K.size(0)
            if self.training and batch_size == 1:
                pass
            else:
                K = K.transpose(1, 2)
                K = self.batch_norm_attn(K)
                K = K.transpose(1, 2)

        combined = K * Q
        scores = self.w(combined).squeeze(-1)

        if not self.post_softmax_dropout:
            scores = self.attention_dropout(scores)

        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask, float('-inf'))

        attention_scores = F.softmax(scores, dim=1)

        if self.post_softmax_dropout:
            attention_scores = self.attention_dropout(attention_scores)
            attn_sum = attention_scores.sum(dim=1, keepdim=True).clamp(min=1e-8)
            attention_scores = attention_scores / attn_sum

        return attention_scores

    def forward(self, F_features, return_attention=False, attention_mask=None):
        """
        Forward pass with optional attention weight return for diagnostics.

        Args:
            F_features: Input features [batch_size, num_instances, d_model]
            return_attention: Whether to return attention weights for diagnostics
            attention_mask: Optional boolean mask [batch_size, num_instances] where True = valid.

        Returns:
            class_scores: Classification scores [batch_size, num_classes]
            attention_scores (optional): Attention weights [batch_size, num_instances]
        """
        attention_scores = self.compute_attention(F_features, attention_mask=attention_mask)
        pooled_features = torch.einsum('bif,bi->bf', F_features, attention_scores)
        
        if self.use_layer_norm:
            pooled_features = self.layer_norm_pooled(pooled_features)
        elif self.use_batch_norm:
            if self.training and pooled_features.size(0) == 1:
                pass
            else:
                pooled_features = self.batch_norm_pooled(pooled_features)
        
        pooled_features = self.dropout(pooled_features)
        
        class_scores = self.classifier(pooled_features)
        
        if return_attention:
            return class_scores, attention_scores
        else:
            return class_scores
    
    def get_attention_weights(self, F_features):
        """
        Get attention weights for diagnostic analysis.
        
        Args:
            F_features: Input features [batch_size, num_instances, d_model]
            
        Returns:
            attention_weights: Attention weights [batch_size, num_instances]
        """
        self.eval()
        with torch.no_grad():
            attention_weights = self.compute_attention(F_features)
        return attention_weights
    
    def forward_with_intermediates(self, F_features):
        """
        Forward pass that returns intermediate representations for analysis.
        
        Args:
            F_features: Input features [batch_size, num_instances, d_model]
            
        Returns:
            dict: Dictionary containing intermediate representations
        """
        self.eval()
        intermediates = {}
        
        with torch.no_grad():
            intermediates['input_features'] = F_features.clone()
            
            F_features_dropped = self.dropout(F_features)
            K = torch.tanh(self.V(F_features_dropped))
            Q = torch.sigmoid(self.U(F_features_dropped))
            
            intermediates['attention_K'] = K.clone()
            intermediates['attention_Q'] = Q.clone()
            
            if self.use_skip_connection:
                if hasattr(self, 'skip_proj'):
                    residual = self.skip_proj(F_features_dropped)
                else:
                    residual = F_features_dropped
                K = K + residual
            
            if self.use_layer_norm:
                K = self.layer_norm_attn(K)
            elif self.use_batch_norm:
                batch_size = K.size(0)
                if self.training and batch_size == 1:
                    pass
                else:
                    K = K.transpose(1, 2)
                    K = self.batch_norm_attn(K)
                    K = K.transpose(1, 2)
            
            combined = K * Q
            scores = self.w(combined).squeeze(-1)
            scores = self.attention_dropout(scores)
            
            intermediates['attention_scores_raw'] = scores.clone()
            
            attention_scores = F.softmax(scores, dim=1)
            intermediates['attention_weights'] = attention_scores.clone()
            
            pooled_features = torch.einsum('bif,bi->bf', F_features, attention_scores)
            intermediates['pooled_features'] = pooled_features.clone()
            
            if self.use_layer_norm:
                pooled_features = self.layer_norm_pooled(pooled_features)
            elif self.use_batch_norm:
                if self.training and pooled_features.size(0) == 1:
                    pass
                else:
                    pooled_features = self.batch_norm_pooled(pooled_features)
            
            pooled_features = self.dropout(pooled_features)
            intermediates['final_features'] = pooled_features.clone()
            
            class_scores = self.classifier(pooled_features)
            intermediates['class_scores'] = class_scores.clone()
            
        return intermediates
    
    def analyze_attention_patterns(self, dataloader, device=None, max_batches=None):
        """
        Analyze attention patterns across a dataset for diagnostic purposes.
        
        Args:
            dataloader: DataLoader to analyze
            device: Device to use for computation
            max_batches: Maximum number of batches to analyze (None = all)
            
        Returns:
            dict: Dictionary with attention pattern statistics
        """
        if device is None:
            device = next(self.parameters()).device
        
        self.eval()
        
        all_attention_entropies = []
        all_max_attentions = []
        all_top_k_percentages = []
        attention_per_class = {i: [] for i in range(self.num_classes)}
        
        with torch.no_grad():
            for batch_idx, (features, labels) in enumerate(dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                
                features = features.to(device)
                labels = labels.to(device)
                
                attention_weights = self.compute_attention(features)
                
                for i in range(features.size(0)):
                    bag_features = features[i]
                    non_zero_mask = torch.any(bag_features != 0, dim=1)
                    actual_instances = torch.sum(non_zero_mask).item()
                    
                    if actual_instances > 0:
                        bag_attention = attention_weights[i, :actual_instances]
                        label = labels[i].item()
                        
                        entropy = -torch.sum(bag_attention * torch.log(bag_attention + 1e-8)).item()
                        all_attention_entropies.append(entropy)
                        
                        max_attention = torch.max(bag_attention).item()
                        all_max_attentions.append(max_attention)
                        
                        if actual_instances >= 3:
                            top_3_attention = torch.sum(torch.topk(bag_attention, 3)[0]).item()
                            all_top_k_percentages.append(top_3_attention)
                        
                        attention_per_class[label].append({
                            'entropy': entropy,
                            'max_attention': max_attention,
                            'mean_attention': torch.mean(bag_attention).item(),
                            'std_attention': torch.std(bag_attention).item()
                        })
        
        stats = {
            'overall_stats': {
                'mean_entropy': torch.tensor(all_attention_entropies).mean().item(),
                'std_entropy': torch.tensor(all_attention_entropies).std().item(),
                'mean_max_attention': torch.tensor(all_max_attentions).mean().item(),
                'std_max_attention': torch.tensor(all_max_attentions).std().item(),
                'mean_top_k_percentage': torch.tensor(all_top_k_percentages).mean().item() if all_top_k_percentages else 0.0,
                'n_bags': len(all_attention_entropies)
            },
            'per_class_stats': {}
        }
        
        for class_idx, class_data in attention_per_class.items():
            if class_data:
                stats['per_class_stats'][class_idx] = {
                    'mean_entropy': torch.tensor([d['entropy'] for d in class_data]).mean().item(),
                    'mean_max_attention': torch.tensor([d['max_attention'] for d in class_data]).mean().item(),
                    'mean_mean_attention': torch.tensor([d['mean_attention'] for d in class_data]).mean().item(),
                    'n_bags': len(class_data)
                }
        
        return stats


class MeanPoolClassifier(nn.Module):
    def __init__(self, d_model=1024, num_classes=2, latent_dim=512):
        super(MeanPoolClassifier, self).__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.classifier = nn.Linear(d_model, num_classes)
        
        self.W = nn.Parameter(torch.randn(latent_dim,))
        self.K = nn.Parameter(torch.randn(latent_dim, d_model))
        self.Q = nn.Parameter(torch.randn(latent_dim, d_model))
        
    def compute_attention(self, F_features):
        """
        Input is of shape [batch_size, num_F, 1024]
        Output is of shape [batch_size, num_F]
        """
        
        K_transformed = torch.tanh(F_features @ self.K.transpose(0, 1))
        Q_transformed = torch.sigmoid(F_features @ self.Q.transpose(0, 1))
        
        combined_transforms = K_transformed * Q_transformed
        
        attention_scores = combined_transforms @ self.W
        attention_scores = torch.exp(attention_scores)

        attention_scores = attention_scores / attention_scores.sum(dim=1, keepdim=True)

        return attention_scores
    
    def forward(self, F_features, return_attention=False):
        attention_scores = self.compute_attention(F_features)
        
        pooled_features = torch.einsum('bif,bi->bf', F_features, attention_scores)
        
        class_scores = self.classifier(pooled_features)
        
        if return_attention:
            return class_scores, attention_scores
        else:
            return class_scores
    
    def get_attention_weights(self, F_features):
        """Get attention weights for diagnostic analysis."""
        self.eval()
        with torch.no_grad():
            attention_weights = self.compute_attention(F_features)
        return attention_weights


if __name__ == "__main__":
    h5_path = "/media/hddC2/skinAI_features/707582.h5"
    
    with h5py.File(h5_path, 'r') as f:
        F_features = f['features'][:]
        F_features = torch.from_numpy(F_features)

    device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print(f"Batched F_features.shape: {F_features.shape}")

    if F_features is not None:
        F_features = F_features.to(device)
    
    mean_pool_classifier = MeanPoolClassifier(d_model=1024, num_classes=2)
    
    mean_pool_classifier = mean_pool_classifier.to(device)


    
    attention_scores = mean_pool_classifier.compute_attention(F_features)
    print(f"attention_scores.shape: {attention_scores.shape}")

    class_scores = mean_pool_classifier(F_features)
    print(f"class_scores.shape: {class_scores.shape}")
