import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, SAGEConv, Linear
class HypergraphGCN(nn.Module):
    """
    Hypergraph GCN for node classification.
    The model owns learnable node/hyperedge embeddings and concatenates them with
    frequency features from data before message passing.
    """
    def __init__(self,
                 num_nodes: int,
                 num_hyperedges: int,
                 embedding_dim: int,
                 hidden_channels: int,
                 out_channels: int,
                 dropout: float = 0.1):
        """
        - embedding_dim: dimension of the learnable embedding (per node/hyperedge)
        - final input size to conv = 1 (freq) + embedding_dim
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.in_dim = 1 + embedding_dim  # both node & hyperedge will have this size after concat
        self.hidden = hidden_channels
        self.dropout = dropout

        # learnable embeddings (one per node / hyperedge)
        self.node_emb = nn.Embedding(num_nodes, embedding_dim)
        self.hyper_emb = nn.Embedding(num_hyperedges, embedding_dim)

        # initialize embeddings (optional better init)
        nn.init.xavier_uniform_(self.node_emb.weight)
        nn.init.xavier_uniform_(self.hyper_emb.weight)

        # Hetero layers: both relations expect same input dim (self.in_dim)
        self.conv1 = HeteroConv({
            ('node', '_adjacency', 'hyperedge'): SAGEConv(self.in_dim, hidden_channels),
            ('hyperedge', '_adjacency', 'node'): SAGEConv(self.in_dim, hidden_channels)
        }, aggr='mean')

        self.conv2 = HeteroConv({
            ('node', '_adjacency', 'hyperedge'): SAGEConv(hidden_channels, hidden_channels),
            ('hyperedge', '_adjacency', 'node'): SAGEConv(hidden_channels, hidden_channels)
        }, aggr='mean')

        self.conv3 = HeteroConv({
            ('node', '_adjacency', 'hyperedge'): SAGEConv(hidden_channels, hidden_channels),
            ('hyperedge', '_adjacency', 'node'): SAGEConv(hidden_channels, hidden_channels)
        }, aggr='mean')

        self.norm1 = nn.LayerNorm(hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)

        self.classifier = Linear(hidden_channels, out_channels)

    def forward(self, x_dict, edge_index_dict):
        """
        x_dict contains:
          - 'node': [N,1] frequency
          - 'hyperedge': [H,1] frequency
        We augment them with learnable embeddings and then run the hetero convs.
        """
        # device agreements
        device = next(self.parameters()).device
        node_freq = x_dict['node'].to(device)          # [N,1]
        hyper_freq = x_dict['hyperedge'].to(device)   # [H,1]

        # get embeddings and concat
        node_emb = self.node_emb.weight  # [N, emb]
        hyper_emb = self.hyper_emb.weight  # [H, emb]

        node_feat = torch.cat([node_freq, node_emb], dim=1)        # [N, 1+emb]
        hyper_feat = torch.cat([hyper_freq, hyper_emb], dim=1)    # [H, 1+emb]

        x = {'node': node_feat, 'hyperedge': hyper_feat}

        # GNN layers
        x = self.conv1(x, edge_index_dict)
        x['node'] = torch.relu(self.norm1(x['node']))
        x = {k: torch.dropout(v, p=self.dropout, train=self.training) for k, v in x.items()}

        x = self.conv2(x, edge_index_dict)
        x['node'] = torch.relu(self.norm2(x['node']))
        x = {k: torch.dropout(v, p=self.dropout, train=self.training) for k, v in x.items()}

        x = self.conv3(x, edge_index_dict)

        out = self.classifier(x['node'])
        return out