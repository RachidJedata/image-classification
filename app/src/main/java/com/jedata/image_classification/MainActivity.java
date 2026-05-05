package com.jedata.image_classification;

import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.ImageDecoder;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.MediaStore;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.activity.EdgeToEdge;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import org.tensorflow.lite.Interpreter;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class MainActivity extends AppCompatActivity {

    private Interpreter interpreter;
    private List<String> labels;
    private ImageView previewImage;
    private TextView resultText;
    private TextView confidenceText;

    private final ActivityResultLauncher<String> pickImageLauncher =
            registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
                if (uri == null) return;

                try {
                    Bitmap bitmap = loadBitmapFromUri(uri);
                    previewImage.setImageBitmap(bitmap);
                    classifyImage(bitmap);
                } catch (IOException e) {
                    resultText.setText("Failed to load image");
                    confidenceText.setText(e.getMessage());
                }
            });

    private final ActivityResultLauncher<Void> takePhotoLauncher =
            registerForActivityResult(new ActivityResultContracts.TakePicturePreview(), bitmap -> {
                if (bitmap == null) return;
                previewImage.setImageBitmap(bitmap);
                classifyImage(bitmap);
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        setContentView(R.layout.activity_main);
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main), (v, insets) -> {
            Insets systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom);
            return insets;
        });

        previewImage = findViewById(R.id.previewImage);
        resultText = findViewById(R.id.resultText);
        confidenceText = findViewById(R.id.confidenceText);
        Button selectImageButton = findViewById(R.id.selectImageButton);
        Button takePhotoButton = findViewById(R.id.takePhotoButton);

        try {
            interpreter = new Interpreter(loadModelFile());
            labels = loadLabels();
        } catch (IOException e) {
            resultText.setText("Model initialization failed");
            confidenceText.setText(e.getMessage());
        }

        selectImageButton.setOnClickListener(view -> pickImageLauncher.launch("image/*"));
        takePhotoButton.setOnClickListener(view -> takePhotoLauncher.launch(null));
    }

    private Bitmap loadBitmapFromUri(Uri uri) throws IOException {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            ImageDecoder.Source source = ImageDecoder.createSource(getContentResolver(), uri);
            return ImageDecoder.decodeBitmap(source, (decoder, info, src) -> {
                decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
            });
        }
        return MediaStore.Images.Media.getBitmap(getContentResolver(), uri);
    }

    private ByteBuffer loadModelFile() throws IOException {
        try (InputStream inputStream = getResources().openRawResource(R.raw.model_unquant)) {
            byte[] modelBytes = new byte[inputStream.available()];
            int bytesRead = inputStream.read(modelBytes);
            if (bytesRead <= 0) throw new IOException("Empty model file");

            ByteBuffer buffer = ByteBuffer.allocateDirect(modelBytes.length).order(ByteOrder.nativeOrder());
            buffer.put(modelBytes);
            buffer.rewind();
            return buffer;
        }
    }

    private List<String> loadLabels() throws IOException {
        List<String> outputLabels = new ArrayList<>();
        try (InputStream inputStream = getResources().openRawResource(R.raw.labels);
             BufferedReader reader = new BufferedReader(new InputStreamReader(inputStream))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.trim().isEmpty()) outputLabels.add(line.trim());
            }
        }
        return outputLabels;
    }

    private void classifyImage(Bitmap bitmap) {
        if (interpreter == null || labels == null || labels.isEmpty()) {
            resultText.setText("Model not ready");
            confidenceText.setText("");
            return;
        }

        int[] inputShape = interpreter.getInputTensor(0).shape();
        int inputHeight = inputShape[1];
        int inputWidth = inputShape[2];

        // Ensure we are working with a software bitmap for pixel access
        Bitmap softwareBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, false);
        Bitmap scaledBitmap = Bitmap.createScaledBitmap(softwareBitmap, inputWidth, inputHeight, true);
        ByteBuffer inputBuffer = ByteBuffer.allocateDirect(4 * inputWidth * inputHeight * 3).order(ByteOrder.nativeOrder());

        for (int y = 0; y < inputHeight; y++) {
            for (int x = 0; x < inputWidth; x++) {
                int pixel = scaledBitmap.getPixel(x, y);
                inputBuffer.putFloat(Color.red(pixel) / 255.0f);
                inputBuffer.putFloat(Color.green(pixel) / 255.0f);
                inputBuffer.putFloat(Color.blue(pixel) / 255.0f);
            }
        }
        inputBuffer.rewind();

        float[][] output = new float[1][labels.size()];
        interpreter.run(inputBuffer, output);

        int bestIndex = 0;
        float bestScore = output[0][0];
        for (int i = 1; i < output[0].length; i++) {
            if (output[0][i] > bestScore) {
                bestScore = output[0][i];
                bestIndex = i;
            }
        }

        resultText.setText("Prediction: " + labels.get(bestIndex));
        confidenceText.setText(String.format(Locale.US, "Confidence: %.2f%%", bestScore * 100f));
    }

    @Override
    protected void onDestroy() {
        if (interpreter != null) interpreter.close();
        super.onDestroy();
    }
}
