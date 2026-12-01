#include <iostream>
#include <vector>
#include <random>
#include <cmath>

std::random_device rd;
std::mt19937 gen(rd());
std::uniform_real_distribution<float> dist(0.0f, 1.0f);

struct Node {
public:
	std::vector<float> weights;
	float bias = 0.0f, output = 0.0f;

	float learning_rate = 0.1f;

	void create_node(int inputs_count) {
		weights.resize(inputs_count);

		for (int i = 0; i < inputs_count; i++) {
			weights[i] = dist(gen) * 2.0f - 1.0f;
		}

		bias = dist(gen) * 2.0f - 1.0f;
	}

	float activate(std::vector<float>& inputs) {
		float sum = bias;

		for (size_t i = 0; i < inputs.size(); i++) {
			sum += inputs[i] * weights[i];
		}

		output = sigmoid(sum);

		return output;
	}

	float sigmoid(float x) {
		return 1.0f / (1.0f + std::exp(-x));
	}

	float sigmoid_derivative() {
		return output * (1 - output);
	}

	void update_weights(std::vector<float>& inputs, float delta) {
		for (size_t i = 0; i < weights.size(); i++) {
			weights[i] += learning_rate * delta * inputs[i];
		}

		bias += learning_rate * delta;
	}
};

struct Layer {
public:
	std::vector<Node> nodes;

	void create(int nodes_count, int inputs_count_per_node) {
		for (int i = 0; i < nodes_count; i++) {
			Node node;
			node.create_node(inputs_count_per_node);

			nodes.push_back(node);
		}
	}

	std::vector<float> forward(std::vector<float>& inputs) {
		std::vector<float> outputs;

		for (size_t i = 0; i < nodes.size(); i++) {
			outputs.push_back(nodes[i].activate(inputs));
		}

		return outputs;
	}
};

struct Network {
public:
	std::vector<Layer> layers;

	void generate_network(int input_size, std::vector<int>& hidden_sizes,
		int output_size)
	{
		int prev_size = input_size;

		for (size_t i = 0; i < hidden_sizes.size(); i++) {
			Layer layer;
			layer.create(hidden_sizes[i], prev_size);
			layers.push_back(layer);
			prev_size = hidden_sizes[i];
		}

		Layer layer;
		layer.create(output_size, prev_size);
		layers.push_back(layer);
	}

	float forward(std::vector<float>& inputs) {
		std::vector<float> outputs;
		outputs = inputs;

		for (size_t i = 0; i < layers.size(); i++) {
			outputs = layers[i].forward(outputs);
		}

		return outputs[0];
	}

	void train(std::vector<float>& inputs,
		std::vector<float>& targets)
	{
		std::vector<std::vector<float>> activations;
		std::vector<float> current = inputs;

		activations.push_back(current);

		for (size_t i = 0; i < layers.size(); i++) {
			current = layers[i].forward(current);
			activations.push_back(current);
		}

		std::vector<std::vector<float>> deltas;
		deltas.resize(layers.size());

		int last = (int)layers.size() - 1;

		deltas[last].resize(layers[last].nodes.size());

		for (size_t i = 0; i < layers[last].nodes.size(); i++) {
			float output = layers[last].nodes[i].output;
			float error = targets[i] - output;
			deltas[last][i] = error * layers[last].nodes[i].sigmoid_derivative();
		}

		for (int l = (int)layers.size() - 2; l >= 0; l--) {
			deltas[l].resize(layers[l].nodes.size());

			for (size_t i = 0; i < layers[l].nodes.size(); i++) {
				float error = 0;

				for (size_t j = 0; j < layers[l + 1].nodes.size(); j++) {
					error += deltas[l + 1][j] * layers[l + 1].nodes[j].weights[i];
				}

				deltas[l][i] = error * layers[l].nodes[i].sigmoid_derivative();
			}
		}

		for (size_t l = 0; l < layers.size(); l++) {
			for (size_t i = 0; i < layers[l].nodes.size(); i++) {
				layers[l].nodes[i].update_weights(activations[l], deltas[l][i]);
			}
		}
	}
};

struct training_example {
public:
	std::vector<float> inputs;
	std::vector<float> wanted_outputs;
};

int main() {
	Network net;
	training_example example;

	std::vector<training_example> examples;

	std::vector<int> hidden;

	hidden.resize(2);
	hidden[0] = 5;
	hidden[1] = 5;

	net.generate_network(2, hidden, 1);

	example.inputs = { 0.0f, 0.0f };
	example.wanted_outputs = { 0.0f };
	examples.push_back(example);
	example.inputs = { 0.0f, 1.0f };
	example.wanted_outputs = { 1.0f };
	examples.push_back(example);
	example.inputs = { 1.0f, 0.0f };
	example.wanted_outputs = { 1.0f };
	examples.push_back(example);
	example.inputs = { 1.0f, 1.0f };
	example.wanted_outputs = { 0.0f };
	examples.push_back(example);

	std::cout << "started training.." << std::endl;

	for (int i = 0; i < 20000000; i++) {
		for (size_t j = 0; j < examples.size(); j++) {
			net.train(examples[j].inputs, examples[j].wanted_outputs);

			if (i % 1000 == 0) {
				std::cout << "inputs :" << examples[j].inputs[0] << ", " <<
					examples[j].inputs[1] << ", => " << net.forward(examples[j].inputs) <<
					", wanted: " << examples[j].wanted_outputs[0] << std::endl;
			}
		}

		if (i % 1000 == 0) {
			std::cout << "===================================================" << std::endl;
		}
	}
}