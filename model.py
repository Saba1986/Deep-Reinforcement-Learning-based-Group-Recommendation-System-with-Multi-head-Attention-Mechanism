#!/usr/bin/env python
# coding: utf-8

# In[2]:


#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""
Models
"""
from typing import Tuple

import torch
import torch.nn as nn


class Actor(nn.Module):
    """
    Actor Network
    """

    def __init__(self, embedded_state_size: int, action_weight_size: int, hidden_sizes: Tuple[int]):
        """
        Initialize Actor

        :param embedded_state_size: embedded state size
        :param action_weight_size: embedded action size
        :param hidden_sizes: hidden sizes
        """
        super(Actor, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(embedded_state_size, hidden_sizes[0]),
            nn.LayerNorm(hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.LayerNorm(hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], action_weight_size),
        )

    def forward(self, embedded_state):
        """
        Forward

        :param embedded_state: embedded state
        :return: action weight
        """
        return self.net(embedded_state)


class Critic(nn.Module):
    """
    Critic Network
    """

    def __init__(self, embedded_state_size: int, embedded_action_size: int, hidden_sizes: Tuple[int]):
        """
        Initialize Critic

        :param embedded_state_size: embedded state size
        :param embedded_action_size: embedded action size
        :param hidden_sizes: hidden sizes
        """
        super(Critic, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(embedded_state_size + embedded_action_size, hidden_sizes[0]),
            nn.LayerNorm(hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.LayerNorm(hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], 1)
        )

    def forward(self, embedded_state, embedded_action):
        """
        Forward

        :param embedded_state: embedded state
        :param embedded_action: embedded action
        :return: Q value
        """
        return self.net(torch.cat([embedded_state, embedded_action], dim=-1))


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module
    """

    def __init__(self, embedding_size: int, num_heads: int, dropout_rate: float):
        """
        Initialize Multi-Head Attention
        :param embedding_size: embedding size
        :param num_heads: number of attention heads
        :param dropout_rate: dropout rate
        """
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.head_size = embedding_size // num_heads

        self.query_projection = nn.Linear(embedding_size, embedding_size)
        self.key_projection = nn.Linear(embedding_size, embedding_size)
        self.value_projection = nn.Linear(embedding_size, embedding_size)
        self.output_projection = nn.Linear(embedding_size, embedding_size)

        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, queries, keys, values):
        """
        Forward
        :param queries: query tensor
        :param keys: key tensor
        :param values: value tensor
        :return: output tensor
        """
        batch_size = queries.size(0)

        # Project queries, keys, and values
        projected_queries = self.query_projection(queries)
        projected_keys = self.key_projection(keys)
        projected_values = self.value_projection(values)

        # Reshape projected tensors for multi-head attention
        projected_queries = projected_queries.view(batch_size, -1, self.num_heads, self.head_size)
        projected_keys = projected_keys.view(batch_size, -1, self.num_heads, self.head_size)
        projected_values = projected_values.view(batch_size, -1, self.num_heads, self.head_size)

        # Transpose dimensions for matrix multiplication
        projected_queries = projected_queries.transpose(1, 2)
        projected_keys = projected_keys.transpose(1, 2)
        projected_values = projected_values.transpose(1, 2)

        # Compute attention scores
        attention_scores = torch.matmul(projected_queries, projected_keys.transpose(-2, -1))
        attention_scores = attention_scores / (self.head_size ** 0.5)  # Scale by head size

        # Apply softmax to get attention weights
        attention_weights = torch.softmax(attention_scores, dim=-1)

        # Apply dropout
        attention_weights = self.dropout(attention_weights)

        # Apply attention weights to values
        attention_output = torch.matmul(attention_weights, projected_values)

        # Transpose and reshape attention output
        attention_output = attention_output.transpose(1, 2)
        attention_output = attention_output.contiguous().view(batch_size, -1, self.num_heads * self.head_size)

        # Project attention output
        output = self.output_projection(attention_output)
        return output
         


class Embedding(nn.Module):
    """
    Embedding Network
    """

    def __init__(self, embedding_size: int, user_num: int, item_num: int, num_heads: int, dropout_rate: float):
        """
        Initialize Embedding
        :param embedding_size: embedding size
        :param user_num: number of users
        :param item_num: number of items
        :param num_heads: number of attention heads
        :param dropout_rate: dropout rate
        """
        super(Embedding, self).__init__()
        self.user_embedding = nn.Embedding(user_num + 1, embedding_size)
        self.item_embedding = nn.Embedding(item_num + 1, embedding_size)
        self.user_multihead_attention = MultiHeadAttention(embedding_size, num_heads, dropout_rate)

    def forward(self, group_members, history):
        """
        Forward
        :param group_members: group members
        :param history: history of items
        :return: embedded state
        """
        embedded_group_members = self.user_embedding(group_members)
#        print("embedded_group_members" , embedded_group_members)
#        print("embedded_group_members.shape" , embedded_group_members.shape)

        embedded_history = self.item_embedding(history)
    
        #Apply multi-head attention to group members
#        group_member_attentions = self.user_softmax(self.user_attention(embedded_group_members)) #ghabli
        
        # Apply multi-head attention to group members
        group_member_attentions = self.user_multihead_attention(embedded_group_members, embedded_group_members, embedded_group_members)
        embedded_group = torch.mean(group_member_attentions, dim=1)
#        print("embedded_group shape1:", embedded_group.shape)


#        embedded_group = torch.squeeze(torch.inner(group_member_attentions.T, embedded_group_members.T)) #ghabli


        # Squeeze the tensor to [32]
    
    
#        embedded_group = embedded_group.view(-1) #add
        embedded_group = torch.sum(embedded_group, dim=-2)
    
#        print("embedded_group shape:", embedded_group.shape)
        
        # Flatten and concatenate embedded history
        embedded_history = torch.flatten(embedded_history, start_dim=-2)

        
#        print("embedded_group" , embedded_group)  #Add kardam
#        print ("embedded_group.shape" , embedded_group.shape)  #Add kardam
        
#        print("embedded_history" , embedded_history)  #Add kardam
#        print ("embedded_history.shape" , embedded_history.shape)  #Add kardam

        embedded_state = torch.cat([embedded_group, embedded_history], dim=-1)
#        print("embedded_state" , embedded_state)  #Add kardam
#        print("embedded_state.shape" , embedded_state.shape)  #Add kardam
        
        return embedded_state


# In[ ]:


#        print("embedded_group" , embedded_group)  #Add kardam
#        print ("embedded_group.shape" , embedded_group.shape)  #Add kardam
        
#        print("embedded_history" , embedded_history)  #Add kardam
#        print ("embedded_history.shape" , embedded_history.shape)  #Add kardam

#        embedded_group = embedded_group.unsqueeze(0)  # Add a new dimension with size 1 at the beginning
#        embedded_history = embedded_history.unsqueeze(0)  # Add a new dimension with size 1 at the beginning


#        embedded_group_expanded = torch.unsqueeze(embedded_group, dim=0)  # Shape: [1, 1, 32]
#        embedded_state = torch.cat([embedded_group_expanded, embedded_history], dim=1)

