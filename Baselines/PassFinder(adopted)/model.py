import torch.nn as nn
import torch


class ContextModel(nn.Module):
    """
    PassFinder ContextModel with DYNAMIC size calculation
    This version automatically calculates the correct fc1 input size
    """
    def __init__(self, input_size, max_length=800):
        super(ContextModel, self).__init__()
        self.input_size = input_size
        self.max_length = max_length
        
        # Conv layers - following original PassFinder architecture exactly
        self.conv1 = nn.Sequential(
            nn.Conv1d(input_size, 256, kernel_size=7, stride=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=3)
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=3)
        )

        self.conv3 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, stride=1),
            nn.ReLU()
        )

        self.conv4 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, stride=1),
            nn.ReLU()
        )

        self.conv5 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, stride=1),
            nn.ReLU()
        )

        self.conv6 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, stride=1),
            nn.ReLU()
        )

        # Calculate the output size dynamically based on actual input dimensions
        self._conv_output_size = self._calculate_conv_output_size()
        
        self.fc1 = nn.Sequential(
            nn.Linear(self._conv_output_size, 4096),
            nn.ReLU(),
            nn.Dropout(p=0.5)
        )

        self.fc2 = nn.Sequential(
            nn.Linear(4096, 512),
            nn.ReLU(),
            nn.Dropout(p=0.5)
        )

        # 3 classes: 0: no leakage, 1: strong leakage, 2: weak leakage
        self.fc3 = nn.Linear(512, 3)
        self.log_softmax = nn.LogSoftmax(dim=1)

    def _calculate_conv_output_size(self):
        """Calculate the flattened size after all conv layers"""
        # Create dummy input with actual dimensions
        dummy_input = torch.zeros(1, self.input_size, self.max_length)
        
        with torch.no_grad():
            x = self.conv1(dummy_input)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            x = self.conv6(x)
            
        return x.view(1, -1).size(1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)

        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        x = self.log_softmax(x)

        return x 


def calculate_conv_output_size(input_size, max_length):
    """
    Helper function to calculate conv output size for different configurations
    Useful for determining the correct fc1 input size
    """
    conv_layers = nn.Sequential(
        nn.Conv1d(input_size, 256, kernel_size=7, stride=1),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=3, stride=3),
        nn.Conv1d(256, 256, kernel_size=3, stride=1),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=3, stride=3),
        nn.Conv1d(256, 256, kernel_size=3, stride=1),
        nn.ReLU(),
        nn.Conv1d(256, 256, kernel_size=3, stride=1),
        nn.ReLU(),
        nn.Conv1d(256, 256, kernel_size=3, stride=1),
        nn.ReLU(),
        nn.Conv1d(256, 256, kernel_size=3, stride=1),
        nn.ReLU()
    )
    
    dummy_input = torch.zeros(1, input_size, max_length)
    
    with torch.no_grad():
        x = conv_layers(dummy_input)
        
    flattened_size = x.view(1, -1).size(1)
    
    print(f"Input size: {input_size}")
    print(f"Max length: {max_length}")
    print(f"Conv output size (flattened): {flattened_size}")
    
    return flattened_size


if __name__ == '__main__':
    import string
    
    print("="*60)
    print("Testing ContextModel with alphabet_size=100")
    print("="*60)
    
    alphabet_size = 100
    max_length = 800
    
    model = ContextModel(alphabet_size, max_length)
    test_input = torch.randn(2, alphabet_size, max_length)
    output = model(test_input)
    
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output classes: {output.shape[1]} (should be 3)")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n" + "="*60)
    print("Size calculations for different alphabet sizes")
    print("="*60)
    
    print("\nFor alphabet_size=100, max_length=512:")
    size_100 = calculate_conv_output_size(100, 512)